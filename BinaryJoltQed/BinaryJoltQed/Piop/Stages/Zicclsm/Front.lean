import BinaryJoltQed.Piop.Stages.Zicclsm.FieldTables
import BinaryJoltQed.Piop.Stages.Zicclsm.Gathers
import BinaryJoltQed.Piop.Stages.Zicclsm.OuterCert
import BinaryJoltQed.Piop.Stages.Zicclsm.ValueBindCert

/-!
# The front of the `RV64I_Zicclsm` verifier: `spartan.outer`, the value bind, `router.slots`

The mask-2 verifier runs `spartan.outer` (stage 1), the straddle value bind (stage 1.5) and
`router.slots` (stage 2) in this order. `outerToSlotsZicclsm` composes the three stages and
`outerToSlotsZicclsm_cert` certifies it with the error `(4t + 61 + valGather) / |F|`: the
`(4t + 25) / |F|` of `spartan.outer`, the `valGather / |F|` of the value bind and the `36 / |F|`
of `router.slots`.

The wiring, one row per stage: the stage, its input, and what it takes from the earlier outputs.

| Stage | Input | Read from earlier outputs |
|---|---|---|
| `spartanOuterZicclsmStage` | the empty input | nothing |
| `Zicclsm.straddleValueBindStage` | the outer output `y` | all of `y`, passed on as `v.claims` |
| `routerSlotsZicclsmStage` | `zicclsmFrontInput v` | `ρ₁`, `r₁`, `values` of `v.claims`; `v` |

Here `v : ValueBindOutput` is the value bind's output: the outer output `v.claims` and each
declared family's point, fields and coefficients (`v.load`, `v.store`).

The seams:

* **Stage 1 to stage 1.5.** The value bind starts from the outer claims (`az`, `bz`, `cz` are the
  lane factors at `(ρ₁, r₁)`) with an empty gather sum, and reads the value identity of every
  declared family, which passes beside `spartan.outer`.
* **Stage 1.5 to stage 2.** `router.slots` reads the outer point and values under the value bind's
  claims (`zicclsmFrontInput`) and the value bind's summed gather claim. Its gathers are built from
  the cells of the field tables (`Zicclsm.valueBindPolys`), so their polynomial sums over the
  word-bit cube to the value bind's true gather sum by construction (`GatherPolys.holds_iff`):
  the claim that flows into `router.slots` is the summed claim and no premise links the two.
* **The side family of `router.slots`** (`frontSide`): the one claim of the value bind that
  `router.slots` does not consume, the store increment claim (`Zicclsm.ValueBindDeltaHolds`),
  passes through as a constant side polynomial, zero exactly when it holds; and a family of side
  polynomials on the committed data (for the protection tables, `bitSlotSide`), whose zero claims
  pass beside stages 1 and 1.5. No family carries the overlap of the port reads with the native
  protected stores, which only `memory.read` tests. It vanishes on the cube by
  `portOverlapResidual_eq_zero_of_zicclsmPre`, whose hypotheses are the input claims of the
  Zicclsm PIOP (`pre : ZicclsmPre adm view bitsOf d`) and that every port read falls on the cycle
  of a live record (`reads : PortReadsAtRecords adm view H d`). The port tables `H` are
  parameters: neither `ZicclsmPre` nor the input claims of this front give `reads`.

The other claims of the value bind are consumed by `router.slots`, as in Rust, where the slots
reader takes the outer claims and the summed gather claim and the value bind hands on only the
store's `delta_claim`. The seam proof recovers them from the input claims of `router.slots`: the
outer values from its value claim, and the summed gather claim from its gathers' claim
(`GatherPolys.holds_iff`), or, with no family, from the empty gather sum
(`Zicclsm.valueBindOutputAcc_start_claimed`).

## Main definitions

* `zicclsmFrontInput`: the input claims of `router.slots`, the outer point and values that the
  value bind passes on (`Zicclsm.ValueBindOutput.claims`) beside its output.
* `zicclsmFrontDelta`: the store increment claim (`Zicclsm.ValueBindDeltaHolds`), which the
  front carries.
* `frontSide`: the side family of `router.slots`.
* `outerToSlotsZicclsm`: the three stages in sequence.

## Main statements

* `outerToSlotsZicclsm_cert`: the three stages are certified, from a vanishing lane residual,
  true value identities and zero data side polynomials to the claims of `router.slots` and the
  store increment claim, for any cell maps `CL`, `CS` and any data side family `dataSide` with
  the degree bound `deg` (each polynomial of degree at most two in each variable).
* `outerToSlotsZicclsm_errBound`: its error is `(4t + 61 + valGather) / |F|`.
* `frontSide_zero_iff`, `frontSide_post_iff`: the side claims before and after `router.slots`.

## References

* `crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:237-256`: the value bind runs
  after the outer stream.
* `crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs:192-223`: the slots are read after
  it.
* `crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs:200-209`: the value bind hands on the
  store's `delta_claim`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive (OracleBundle)
open BinaryJoltQed.Protocol
open BinaryJoltQed.Protocol.EvalContext (mleAt)
open BinaryJoltQed.Verifier.Transcript (F128)
open scoped ENNReal

variable {O : OracleBundle}

/-! ## The seam from the value bind to `router.slots` -/

namespace Zicclsm

variable {X : Type} (TL : (m : ℕ) → O.Data → Fin (3 + 0) → Fin (2 ^ (m + 6)) → F128)
  (TS : (m : ℕ) → O.Data → Fin (3 + 1) → Fin (2 ^ (m + 7)) → F128)

/-- With no declared store family the increment claim holds. -/
theorem valueBindDeltaHolds_of_store_eq_none {occ : ZicclsmOccupancy} (h : occ.store = none)
    (y : ValueBindOutput X occ) (d : O.Data) : ValueBindDeltaHolds TS y d := by
  rcases occ with ⟨_, _ | _⟩
  · trivial
  · cases h

/-- **The claims after the value bind, split**: the summed gather claim, the claims before the
value bind apart from their gather sum, and the store increment claim. -/
theorem valueBindOutputAcc_holds_iff (A : GatherAcc O X) {occ : ZicclsmOccupancy}
    (y : ValueBindOutput X occ) (d : O.Data) :
    (valueBindOutputAcc A TL TS occ).Holds y d ↔
      ((valueBindOutputAcc A TL TS occ).claimed y = (valueBindOutputAcc A TL TS occ).actual y d) ∧
        A.rest y.claims d ∧ ValueBindDeltaHolds TS y d :=
  Iff.rfl

/-- **With no declared family the summed gather claim holds**: the value bind starts from an empty
gather sum and adds nothing. -/
theorem valueBindOutputAcc_start_claimed (Pre : X → O.Data → Prop) {occ : ZicclsmOccupancy}
    (hl : occ.load = none) (hs : occ.store = none) (y : ValueBindOutput X occ) (d : O.Data) :
    (valueBindOutputAcc (GatherAcc.start Pre) TL TS occ).claimed y =
      (valueBindOutputAcc (GatherAcc.start Pre) TL TS occ).actual y d := by
  obtain ⟨load, store⟩ := occ
  dsimp only at hl hs
  subst hl hs
  simp only [valueBindOutputAcc, ValueBindOutput.gatherSum, GatherAcc.start, IfDeclared.elim,
    add_zero]

end Zicclsm

open Zicclsm (ValueBindOutput GatherAcc GatherPolys FamilyCells)

/-- **The input claims of `router.slots`** under the value bind's claims `y`: the outer point and
values that the value bind passes on, and `y` itself for the gathers. -/
def zicclsmFrontInput {t : ℕ} {occ : ZicclsmOccupancy}
    (y : ValueBindOutput (LaneOuterOutput t) occ) :
    SlotsPrefixInput t (ValueBindOutput (LaneOuterOutput t) occ) :=
  ⟨y.claims.ρ₁, y.claims.r₁, y.claims.values, y⟩

variable {logT : ℕ} {Γ ι : Type}

open scoped Classical in
/-- **The side family of `router.slots` in the front**: at `none` the constant polynomial that is
zero exactly when the claim `Carry` of the value bind's output holds, so that it passes through
the stage; at `some i` the side polynomial `dataSide d i` on the committed data. In the front
`Carry` is the store increment claim (`Zicclsm.ValueBindDeltaHolds`), the one claim of the value
bind that `router.slots` does not consume. -/
def frontSide (Carry : Γ → O.Data → Prop) (dataSide : O.Data → ι → MvPolynomial (Fin 17) F128) :
    SlotsPrefixInput logT Γ → O.Data → Option ι → MvPolynomial (Fin 17) F128
  | y, d, none => MvPolynomial.C (if Carry y.gathers d then 0 else 1)
  | _, d, some i => dataSide d i

variable (Carry : Γ → O.Data → Prop) (dataSide : O.Data → ι → MvPolynomial (Fin 17) F128)

/-- The side family has degree at most two in each slot variable when the data family has. -/
theorem degreeOf_frontSide_le (deg : ∀ d i j, (dataSide d i).degreeOf j ≤ 2) :
    ∀ (y : SlotsPrefixInput logT Γ) d i j, (frontSide Carry dataSide y d i).degreeOf j ≤ 2
  | _, _, none, j => (MvPolynomial.degreeOf_C _ j).trans_le (Nat.zero_le 2)
  | _, d, some i, j => deg d i j

/-- The constant side polynomial is zero, and vanishes at `x`, exactly when `Carry` holds. -/
theorem frontSide_none_iff (y : SlotsPrefixInput logT Γ) (d : O.Data) (x : Fin 17 → F128) :
    (frontSide Carry dataSide y d none = 0 ↔ Carry y.gathers d) ∧
      (MvPolynomial.eval x (frontSide Carry dataSide y d none) = 0 ↔ Carry y.gathers d) := by
  unfold frontSide
  rw [MvPolynomial.C_eq_zero, MvPolynomial.eval_C]
  split_ifs with h <;> simp only [h, one_ne_zero, and_self]

/-- **The side input claims**: the carried claim and the data side claims. -/
theorem frontSide_zero_iff (y : SlotsPrefixInput logT Γ) (d : O.Data) :
    (∀ i, frontSide Carry dataSide y d i = 0) ↔
      Carry y.gathers d ∧ ∀ i, dataSide d i = 0 :=
  ⟨fun h => ⟨((frontSide_none_iff Carry dataSide y d 0).1.mp (h none)), fun i => h (some i)⟩,
    fun h i => i.casesOn ((frontSide_none_iff Carry dataSide y d 0).1.mpr h.1) h.2⟩

/-- **The side output claims at the slot point `x`**: the carried claim, passed on, and each
data side polynomial vanishing at `x`. -/
theorem frontSide_post_iff (y : SlotsPrefixInput logT Γ) (d : O.Data) (x : Fin 17 → F128) :
    (∀ i, MvPolynomial.eval x (frontSide Carry dataSide y d i) = 0) ↔
      Carry y.gathers d ∧ ∀ i, MvPolynomial.eval x (dataSide d i) = 0 :=
  ⟨fun h => ⟨((frontSide_none_iff Carry dataSide y d x).2.mp (h none)), fun i => h (some i)⟩,
    fun h i => i.casesOn ((frontSide_none_iff Carry dataSide y d x).2.mpr h.1) h.2⟩

/-! ## The three stages -/

variable (adm : ZicclsmAdmitted) (view : TableView adm.layout O)
  (bitsOf : O.Data → adm.layout.BitTable)

/-- The claims after the value bind of the admitted instance's declared families. -/
abbrev ZicclsmFrontOut : Type :=
  ValueBindOutput (LaneOuterOutput adm.layout.logT) adm.occupancy

/-- The value bind's claims at the start: the outer claims, with an empty gather sum. -/
def zicclsmFrontStart : GatherAcc O (LaneOuterOutput adm.layout.logT) :=
  GatherAcc.start (spartanOuterZicclsmStage adm view bitsOf).Post

/-- The value bind's claims after the declared families. -/
def zicclsmFrontAcc : GatherAcc O (ZicclsmFrontOut adm) :=
  Zicclsm.valueBindOutputAcc (zicclsmFrontStart adm view bitsOf)
    (Zicclsm.loadValueTables adm view bitsOf) (Zicclsm.storeValueTables adm view bitsOf)
    adm.occupancy

/-- **The claim that the front carries out of the value bind**: the store increment claim of the
declared store family (`Zicclsm.ValueBindDeltaHolds`). -/
def zicclsmFrontDelta : ZicclsmFrontOut adm → O.Data → Prop :=
  Zicclsm.ValueBindDeltaHolds (Zicclsm.storeValueTables adm view bitsOf)

variable (CL : (m : ℕ) → FamilyCells O (m + 6) 0 (Zicclsm.loadValueTables adm view bitsOf m))
  (CS : (m : ℕ) → FamilyCells O (m + 7) 1 (Zicclsm.storeValueTables adm view bitsOf m))

/-- The gather polynomials after the declared families. -/
def zicclsmFrontPolys : GatherPolys (zicclsmFrontAcc adm view bitsOf) :=
  Zicclsm.valueBindPolys _ _ (GatherPolys.start _) CL CS adm.occupancy

variable (deg : ∀ d i j, (dataSide d i).degreeOf j ≤ 2)

/-- **The front of the `RV64I_Zicclsm` verifier**: `spartan.outer` beside the value identities
and the data side claims, then the value bind beside the data side claims, then `router.slots`
with the gathers of the field tables' cells and the side family `frontSide`. From a vanishing
mask-2 lane residual, true value identities and zero data side polynomials, it reduces to the
claims of `router.slots`: the folds at the slot point `x`, the data side polynomials vanishing at
`x`, the store increment claim and, with a straddle family, the pending straddle claims. -/
def outerToSlotsZicclsm :
    Stage O SpartanOuterInput
      (ZicclsmSlotsOutput adm.layout.logT (ZicclsmFrontOut adm) adm.occupancy.any) :=
  (((spartanOuterZicclsmStage adm view bitsOf).beside fun d =>
        Zicclsm.StraddleValuesHold (Zicclsm.loadValueTables adm view bitsOf)
          (Zicclsm.storeValueTables adm view bitsOf) adm.occupancy d ∧
          ∀ i, dataSide d i = 0).seq
      ((Zicclsm.straddleValueBindStage (zicclsmFrontStart adm view bitsOf)
          (Zicclsm.loadValueTables adm view bitsOf) (Zicclsm.storeValueTables adm view bitsOf)
          adm.occupancy).beside fun d => ∀ i, dataSide d i = 0) id).seq
    (routerSlotsZicclsmStage adm view bitsOf (zicclsmFrontPolys adm view bitsOf CL CS).slotGathers
      (frontSide (zicclsmFrontDelta adm view bitsOf) dataSide)
      (degreeOf_frontSide_le _ dataSide deg))
    zicclsmFrontInput

/-- **The error of the front** is `(4t + 61 + valGather) / |F|`: `(4t + 25) / |F|` for
`spartan.outer`, `valGather / |F|` for the value bind and `36 / |F|` for `router.slots`. -/
theorem outerToSlotsZicclsm_errBound :
    (outerToSlotsZicclsm dataSide adm view bitsOf CL CS deg).errBound =
      (4 * adm.layout.logT + 61 + adm.occupancy.valGather : ℝ≥0∞) / Fintype.card F128 := by
  dsimp only [outerToSlotsZicclsm, Stage.seq, Stage.beside]
  rw [spartanOuterZicclsmStage_errBound, Zicclsm.straddleValueBindStage_errBound,
    routerSlotsZicclsmStage_errBound, ENNReal.div_add_div_same, ENNReal.div_add_div_same]
  congr 1
  ring

/-- **The seam from `spartan.outer` to the value bind**: the value bind's input claims are the
outer claims, with an empty gather sum, and the value identities of the declared families. -/
theorem zicclsmFront_valueBind_pre (y : LaneOuterOutput adm.layout.logT) (d : O.Data) :
    (Zicclsm.straddleValueBindStage (zicclsmFrontStart adm view bitsOf)
        (Zicclsm.loadValueTables adm view bitsOf) (Zicclsm.storeValueTables adm view bitsOf)
        adm.occupancy).Pre y d ↔
      (spartanOuterZicclsmStage adm view bitsOf).Post y d ∧
        Zicclsm.StraddleValuesHold (Zicclsm.loadValueTables adm view bitsOf)
          (Zicclsm.storeValueTables adm view bitsOf) adm.occupancy d := by
  rw [Zicclsm.straddleValueBindStage_pre]
  exact ⟨fun h => ⟨h.1.2, h.2⟩, fun h => ⟨⟨rfl, h.1⟩, h.2⟩⟩

/-- **The seam from the value bind to `router.slots`**: the value bind's claims and the zero data
side claims are the input claims of `router.slots` at `zicclsmFrontInput v`. The outer values
are its value claim; the summed gather claim is its gathers' input claim by the construction of
the gathers (`GatherPolys.holds_iff`), or, with no family, the empty gather sum
(`Zicclsm.valueBindOutputAcc_start_claimed`); the store increment claim and the data side claims
are its side claims (`frontSide_zero_iff`). -/
theorem zicclsmFront_slots_pre (v : ZicclsmFrontOut adm) (d : O.Data) :
    (Zicclsm.straddleValueBindStage (zicclsmFrontStart adm view bitsOf)
        (Zicclsm.loadValueTables adm view bitsOf) (Zicclsm.storeValueTables adm view bitsOf)
        adm.occupancy).Post v d ∧ (∀ i, dataSide d i = 0) ↔
      (routerSlotsZicclsmStage adm view bitsOf (zicclsmFrontPolys adm view bitsOf CL CS).slotGathers
        (frontSide (zicclsmFrontDelta adm view bitsOf) dataSide)
        (degreeOf_frontSide_le _ dataSide deg)).Pre (zicclsmFrontInput v) d := by
  rw [Zicclsm.straddleValueBindStage_post]
  unfold routerSlotsZicclsmStage
  cases h : adm.occupancy.any
  · dsimp only [zicclsmSlotsForm, routerSlotsOrdinaryStage, Stage.seq, slotsPrefixDraw,
      drawStage]
    rw [frontSide_zero_iff, Zicclsm.valueBindOutputAcc_holds_iff]
    obtain ⟨hl, hs⟩ := adm.records_eq_none_of_any_eq_false h
    exact ⟨fun h => ⟨h.1.2.1, h.1.2.2, h.2⟩, fun h =>
      ⟨⟨Zicclsm.valueBindOutputAcc_start_claimed _ _ _ hl hs v d, h.1, h.2.1⟩, h.2.2⟩⟩
  · dsimp only [zicclsmSlotsForm, prefixRouterSlotsSideStage, Stage.seq, slotsPrefixDraw,
      drawStage]
    rw [frontSide_zero_iff, ZicclsmSlotGathers.toSlotsGathers_holds, GatherPolys.holds_iff,
      Zicclsm.valueBindOutputAcc_holds_iff]
    exact ⟨fun h => ⟨h.1.2.1, h.1.1, h.1.2.2, h.2⟩,
      fun h => ⟨⟨h.2.1, h.1, h.2.2.1⟩, h.2.2.2⟩⟩

/-- **The front of the `RV64I_Zicclsm` verifier is certified**, with the error
`(4t + 61 + valGather) / |F|` (`outerToSlotsZicclsm_errBound`), for every occupancy, all cell
maps `CL` and `CS` of the field tables and every data side family `dataSide`, given `deg` (each
polynomial of `dataSide` has degree at most two in each variable) and no other premise. The
seams are exact (`zicclsmFront_valueBind_pre`, `zicclsmFront_slots_pre`). -/
theorem outerToSlotsZicclsm_cert :
    (outerToSlotsZicclsm dataSide adm view bitsOf CL CS deg).Cert := by
  refine Stage.Cert.seq (Stage.Cert.seq ((spartanOuterZicclsmStage_cert adm view bitsOf).beside _)
    ((Zicclsm.straddleValueBindStage_cert _ _ _ _).beside _) fun y d => ?_)
    (routerSlotsZicclsmStage_cert adm view bitsOf _ _ _)
    fun v d => zicclsmFront_slots_pre dataSide adm view bitsOf CL CS deg v d
  have h := zicclsmFront_valueBind_pre adm view bitsOf y d
  exact ⟨fun o => ⟨h.mpr ⟨o.1, o.2.1⟩, o.2.2⟩,
    fun v => ⟨(h.mp v.1).1, (h.mp v.1).2, v.2⟩⟩

end BinaryJoltQed.Piop.Stages
