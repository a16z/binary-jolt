import BinaryJoltQed.Piop.Stages.Zicclsm.FieldTables
import BinaryJoltQed.Piop.Stages.Zicclsm.Gathers
import BinaryJoltQed.Piop.Stages.Zicclsm.OuterCert
import BinaryJoltQed.Piop.Stages.Zicclsm.ValueBindCert

/-!
# The front of the `RV64I_Zicclsm` verifier: `spartan.outer`, the value bind, `router.slots`

The mask-2 verifier runs `spartan.outer` (stage 1), the straddle value bind (stage 1.5) and
`router.slots` (stage 2) in this order
(`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:242-262` runs the value bind
after the outer stream, and `crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs:192-223`
reads the slots after it). `outerToSlotsZicclsm` composes the three stages and
`outerToSlotsZicclsm_cert` certifies it with the error `(4t + 61 + valGather) / |F|`: the
`(4t + 25) / |F|` of `spartan.outer`, the `valGather / |F|` of the value bind and the `36 / |F|`
of `router.slots`.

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
  protected stores, which only `memory.read` tests; it vanishes on the cube under the input
  claims (`portOverlapResidual_eq_zero_of_pre`).

The other claims of the value bind are consumed by `router.slots`, as in Rust, where the slots
reader takes the outer claims and the summed gather claim and the value bind hands on only the
store's `delta_claim` (`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs:199-208`). The
seam proof recovers them from the input claims of `router.slots`: the outer values from its
value claim, and the summed gather claim from its gathers' claim (`GatherPolys.holds_iff`), or,
with no family, from the empty gather sum (`Zicclsm.valueBindAcc_start_claimed`).

## Main definitions

* `Zicclsm.ValueBindOut.base`, `zicclsmFrontInput`: the outer claims under the value bind's, and
  the input claims of `router.slots`.
* `Zicclsm.ValueBindDeltaHolds`, `zicclsmFrontDelta`: the store increment claim, which the front
  carries.
* `frontSide`: the side family of `router.slots`.
* `outerToSlotsZicclsm`: the three stages in sequence.

## Main statements

* `outerToSlotsZicclsm_cert`, `outerToSlotsZicclsm_errBound`.
* `frontSide_zero_iff`, `frontSide_post_iff`: the side claims before and after `router.slots`.
* `GatherPolys.eval_step_trace`, `GatherPolys.eval_step_ram`: the pending claims of a family at
  the bit point, in the form that `router.cycles` and `memory.read` reduce.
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

variable {X : Type}

/-- **The claims before the value bind** under the value bind's claims. -/
def ValueBindOut.base : {load store : Option ℕ} → ValueBindOut X load store → X
  | none, none, y => y
  | some m, none, y => (show Gathered X (m + 6) 0 from y).claims.claims.claims
  | none, some m, y => (show Gathered X (m + 7) 1 from y).claims.claims.claims
  | some mL, some mS, y =>
    (show Gathered (Gathered X (mL + 6) 0) (mS + 7) 1 from
      y).claims.claims.claims.claims.claims.claims

variable (TL : (m : ℕ) → O.Data → Fin (3 + 0) → Fin (2 ^ (m + 6)) → F128)
  (TS : (m : ℕ) → O.Data → Fin (3 + 1) → Fin (2 ^ (m + 7)) → F128)

/-- **The store increment claim after the value bind**: with a declared store family of record
dimension `m`, its increment field $v_3$ is the true reading $\tilde T_3(z_S)$ of its increment
table at its value point; with none, no claim. This is the one claim of the value bind that no
later stage of the front consumes: Rust pushes it as the committed `delta_claim` of the store
family (`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs:199-208`), which `memory.read`
reduces. -/
def ValueBindDeltaHolds : {load store : Option ℕ} → ValueBindOut X load store → O.Data → Prop
  | _, none, _, _ => True
  | none, some m, y, d =>
    (ValueDraws.ofGathered (show Gathered X (m + 7) 1 from y)).IncrementTrue (TS m) d
  | some mL, some m, y, d =>
    (ValueDraws.ofGathered (show Gathered (Gathered X (mL + 6) 0) (m + 7) 1 from y)).IncrementTrue
      (TS m) d

/-- With no declared store family the increment claim holds. -/
theorem valueBindDeltaHolds_of_store_eq_none :
    ∀ {load store : Option ℕ}, store = none → ∀ (y : ValueBindOut X load store) (d : O.Data),
      ValueBindDeltaHolds TS y d
  | _, none, _, _, _ => trivial
  | _, some _, h, _, _ => nomatch h

/-- **The claims after the value bind, split**: the summed gather claim, the claims before the
value bind apart from their gather sum, and the store increment claim. -/
theorem valueBindAcc_holds_iff (A : GatherAcc O X) :
    ∀ {load store : Option ℕ} (y : ValueBindOut X load store) (d : O.Data),
      (valueBindAcc A TL TS load store).Holds y d ↔
        ((valueBindAcc A TL TS load store).claimed y =
            (valueBindAcc A TL TS load store).actual y d) ∧
          A.rest y.base d ∧ ValueBindDeltaHolds TS y d
  | none, none, _, _ => and_congr_right' ⟨fun h => ⟨h, trivial⟩, fun h => h.1⟩
  | some _, none, _, _ =>
    and_congr_right' ⟨fun h => ⟨h.1, trivial⟩, fun h => ⟨h.1, fun j => j.elim0⟩⟩
  | none, some _, _, _ => Iff.rfl
  | some _, some _, _, _ =>
    and_congr_right' ⟨fun h => ⟨h.1.1, h.2⟩, fun h => ⟨⟨h.1, fun j => j.elim0⟩, h.2⟩⟩

/-- **With no declared family the summed gather claim holds**: the value bind starts from an empty
gather sum and adds nothing. -/
theorem valueBindAcc_start_claimed (Pre : X → O.Data → Prop) :
    ∀ {load store : Option ℕ}, load = none → store = none →
      ∀ (y : ValueBindOut X load store) (d : O.Data),
        (valueBindAcc (GatherAcc.start Pre) TL TS load store).claimed y =
          (valueBindAcc (GatherAcc.start Pre) TL TS load store).actual y d
  | none, none, _, _, _, _ => rfl
  | some _, _, h, _, _, _ => nomatch h
  | none, some _, _, h, _, _ => nomatch h

end Zicclsm

open Zicclsm (ValueBindOut GatherAcc GatherPolys FamilyCells)

/-- **The input claims of `router.slots`** under the value bind's claims `y`: the outer point and
values that the value bind passes on, and `y` itself for the gathers. -/
def zicclsmFrontInput {t : ℕ} {load store : Option ℕ}
    (y : ValueBindOut (LaneOuterOutput t) load store) :
    SlotsPrefixInput t (ValueBindOut (LaneOuterOutput t) load store) :=
  ⟨y.base.ρ₁, y.base.r₁, y.base.values, y⟩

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
  ValueBindOut (LaneOuterOutput adm.layout.logT) adm.occupancy.load adm.occupancy.store

/-- The value bind's claims at the start: the outer claims, with an empty gather sum. -/
def zicclsmFrontStart : GatherAcc O (LaneOuterOutput adm.layout.logT) :=
  GatherAcc.start (spartanOuterZicclsmStage adm view bitsOf).Post

/-- The value bind's claims after the declared families. -/
def zicclsmFrontAcc : GatherAcc O (ZicclsmFrontOut adm) :=
  Zicclsm.valueBindAcc (zicclsmFrontStart adm view bitsOf) (Zicclsm.loadValueTables adm view bitsOf)
    (Zicclsm.storeValueTables adm view bitsOf) adm.occupancy.load adm.occupancy.store

/-- **The claim that the front carries out of the value bind**: the store increment claim of the
declared store family (`Zicclsm.ValueBindDeltaHolds`). -/
def zicclsmFrontDelta : ZicclsmFrontOut adm → O.Data → Prop :=
  Zicclsm.ValueBindDeltaHolds (Zicclsm.storeValueTables adm view bitsOf)

variable (CL : (m : ℕ) → FamilyCells O (m + 6) 0 (Zicclsm.loadValueTables adm view bitsOf m))
  (CS : (m : ℕ) → FamilyCells O (m + 7) 1 (Zicclsm.storeValueTables adm view bitsOf m))

/-- The gather polynomials after the declared families. -/
def zicclsmFrontPolys : GatherPolys (zicclsmFrontAcc adm view bitsOf) :=
  Zicclsm.valueBindPolys _ _ (GatherPolys.start _) CL CS adm.occupancy.load adm.occupancy.store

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
      ((Zicclsm.straddleValueBindNested (zicclsmFrontStart adm view bitsOf)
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
  rw [spartanOuterZicclsmStage_errBound, Zicclsm.straddleValueBindNested_errBound,
    routerSlotsZicclsmStage_errBound, ENNReal.div_add_div_same, ENNReal.div_add_div_same]
  congr 1
  ring

/-- **The front of the `RV64I_Zicclsm` verifier is certified**, with the error
`(4t + 61 + valGather) / |F|` (`outerToSlotsZicclsm_errBound`), for every occupancy, every cell
map of the field tables and every data side family of degree at most two, with no further
premise. The seams are exact: the outer claims and the value identities are the value bind's
input claims, and the value bind's claims are the input claims of `router.slots` with the store
increment claim: the outer values are its value claim and the summed gather claim is its gathers'
input claim by the construction of the gathers. -/
theorem outerToSlotsZicclsm_cert :
    (outerToSlotsZicclsm dataSide adm view bitsOf CL CS deg).Cert := by
  refine Stage.Cert.seq (Stage.Cert.seq ((spartanOuterZicclsmStage_cert adm view bitsOf).beside _)
    ((Zicclsm.straddleValueBindNested_cert _ _ _ _).beside _) fun y d => ?_)
    (routerSlotsZicclsmStage_cert adm view bitsOf _ _ _) fun y d => ?_
  · dsimp only [Stage.beside, id]
    rw [Zicclsm.straddleValueBindNested_pre]
    exact ⟨fun h => ⟨⟨⟨rfl, h.1⟩, h.2.1⟩, h.2.2⟩,
      fun h => ⟨h.1.1.2, h.1.2, h.2⟩⟩
  · dsimp only [Stage.beside]
    rw [Zicclsm.straddleValueBindNested_post]
    unfold routerSlotsZicclsmStage
    cases h : adm.occupancy.any
    · dsimp only [zicclsmSlotsForm, routerSlotsOrdinaryStage, Stage.seq, slotsPrefixDraw,
        drawStage]
      rw [frontSide_zero_iff, Zicclsm.valueBindAcc_holds_iff]
      obtain ⟨hl, hs⟩ := adm.records_eq_none_of_any_eq_false h
      exact ⟨fun h => ⟨h.1.2.1, h.1.2.2, h.2⟩, fun h => ⟨⟨Zicclsm.valueBindAcc_start_claimed _ _ _
        hl hs y d, h.1, h.2.1⟩, h.2.2⟩⟩
    · dsimp only [zicclsmSlotsForm, prefixRouterSlotsSideStage, Stage.seq, slotsPrefixDraw,
        drawStage]
      rw [frontSide_zero_iff, ZicclsmSlotGathers.toSlotsGathers_holds, GatherPolys.holds_iff,
        Zicclsm.valueBindAcc_holds_iff]
      exact ⟨fun h => ⟨h.1.2.1, h.1.1, h.1.2.2, h.2⟩, fun h => ⟨⟨h.2.1, h.1, h.2.2.1⟩, h.2.2.2⟩⟩

/-! ## The pending claims at the bit point -/

namespace Zicclsm

variable {X : Type} {n e : ℕ} {T : O.Data → Fin (3 + e) → Fin (2 ^ n) → F128}
  {A : GatherAcc O X}

/-- **The trace gathers after a family at the bit point `p`**: the earlier trace gathers plus
`∑_j (λ_P ω_P(·, j))~(p) S_P(·, j)~(p)`, the sum over the source indices (the cycles) that
`router.cycles` reduces, with a weight that reads `λ_P`, `z_P` and `p`. -/
theorem GatherPolys.eval_step_trace (P : GatherPolys A) (F : FamilyCells O n e T)
    (y : Gathered X n e) (d : O.Data) (p : Fin 6 → F128) :
    MvPolynomial.eval p ((P.step F).trace y d) =
      MvPolynomial.eval p (P.trace y.claims.claims.claims d) +
        ∑ k, mleAt p (fun b => y.value 0 * cellWeight y.claims.claims.value (F.traceCell d) b k) *
          mleAt p fun b => F.traceSource d b k := by
  rw [← eval_cellGather]
  exact map_add _ _ _

/-- **The RAM gathers after a family at the bit point `p`**: the earlier RAM gathers plus the two
old-word gathers with coefficients `lo_P` and `hi_P`, each a sum over the source indices (the
words and cycles), the virtual read that `memory.read` reduces. -/
theorem GatherPolys.eval_step_ram (P : GatherPolys A) (F : FamilyCells O n e T)
    (y : Gathered X n e) (d : O.Data) (p : Fin 6 → F128) :
    MvPolynomial.eval p ((P.step F).ram y d) =
      MvPolynomial.eval p (P.ram y.claims.claims.claims d) +
        ∑ l : Fin 2, ∑ k, mleAt p (fun b =>
            y.value l.succ * cellWeight y.claims.claims.value (F.ramCell l d) b k) *
          mleAt p fun b => F.ramSource d b k := by
  rw [Fin.sum_univ_two, ← eval_cellGather, ← eval_cellGather]
  change MvPolynomial.eval p (_ + (_ + _)) = _
  rw [map_add, map_add]
  rfl

end Zicclsm

end BinaryJoltQed.Piop.Stages
