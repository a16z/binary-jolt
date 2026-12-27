import BinaryJoltQed.Piop.Stages.Zicclsm.FieldTables
import BinaryJoltQed.Piop.Stages.Zicclsm.Gathers
import BinaryJoltQed.Piop.Stages.Zicclsm.OuterCert
import BinaryJoltQed.Piop.Stages.Zicclsm.ValueBindCert
import BinaryJoltQed.Piop.Stages.ScopeBlock

/-!
# The front of the `RV64I_Zicclsm` verifier: `spartan.outer`, the value bind, `router.slots`

The mask-2 verifier runs `spartan.outer` (stage 1), the straddle value bind (stage 1.5) and
`router.slots` (stage 2) in this order. `outerToSlotsZicclsm` writes the three as one block and
`outerToSlotsZicclsm_cert` certifies it with the error `(4t + 61 + valueBindNumerator) / |F|`: the
`(4t + 25) / |F|` of `spartan.outer`, the `valueBindNumerator / |F|` of the value bind and the
`36 / |F|`
of `router.slots`.

## The block

```
protocol
  input x
  run y ← fun _ => (spartanOuterZicclsmStage adm view bitsOf).script x
  run v ← fun _ => (Zicclsm.straddleValueBindStage start TL TS adm.occupancy).script y
  run s, oracles o ← fun _ => (routerSlotsZicclsmStage adm view bitsOf G side deg).script
    (zicclsmFrontInput v)
  output (ZicclsmFrontOutput.mk s v.store), oracles o
```

* `spartan.outer` draws `τ`, runs `6 + t` rounds of degree three from the claim `0` and checks
  `v' = β · eq(τ, r) · (az · bz + cz)`; it outputs the point `(ρ₁, r₁)` and `az`, `bz`, `cz`.
* The value bind starts from the outer claims `y` with an empty gather sum (`start`, that is
  `zicclsmValueBindStart`). For each declared family, loads first, it draws the point, receives the
  fields of the load and store value tables `TL`, `TS`, checks that they sum to zero and draws
  the coefficients. Its output `v` holds `y` as `v.claims` and each family's draws by name
  (`v.load`, `v.store`).
* `router.slots` reads `ρ₁`, `r₁` and the values of `v.claims` and the summed gather claim of `v`
  (`zicclsmFrontInput v`). It draws the lane pair and the member coefficient (and `α` with a
  family), runs the slot sum-check and checks `v' = c_0 ∑_ρ W_ρ(x) f_ρ`. Its gathers `G` are those
  of the field tables' cells (`zicclsmFrontPolys`), its side family `side` is the data side
  family `dataSide`.

The block outputs the output `s` of `router.slots` and the store family's draws `v.store`, for
the store increment claim (`ZicclsmFrontOutput`); `eval_outerToSlotsZicclsm` states the checks in
transcript order.

## The seams

* **Stage 1 to stage 1.5.** The value bind starts from the outer claims (`az`, `bz`, `cz` are the
  lane factors at `(ρ₁, r₁)`) with an empty gather sum, and reads the value identity of every
  declared family, which passes beside `spartan.outer`.
* **Stage 1.5 to stage 2.** `router.slots` reads the outer point and values under the value bind's
  claims (`zicclsmFrontInput`) and the value bind's summed gather claim. Its gathers are built from
  the cells of the field tables (`Zicclsm.valueBindPolys`), so their polynomial sums over the
  word-bit cube to the value bind's true gather sum by construction (`GatherPolys.holds_iff`):
  the claim that flows into `router.slots` is the summed claim and no premise links the two.
* **The store increment claim** (`zicclsmStoreIncrementClaim`, `Zicclsm.ValueBindDeltaHolds`):
  the one claim of the value bind that `router.slots` does not consume. It is about the store
  family's draws `v.store`, which do not change after the value bind, so it passes beside
  `router.slots` and the block outputs `v.store` as the named field `storeIncrement`.
* **The data side family of `router.slots`** (`dataSide`): side polynomials on the committed data
  (for the protection tables, `bitSlotSide`), whose zero claims pass beside stages 1 and 1.5. No
  family carries the overlap of the port reads with the native protected stores, which only
  `memory.read` tests. It vanishes on the cube under the input claims of the PIOP (`ZicclsmPre`)
  together with `PortReadsAtRecords`, that every port read falls on a record's cycle
  (`portOverlapResidual_eq_zero_of_zicclsmPre`); the front's input claims alone do not give
  `PortReadsAtRecords` for an arbitrary hook table.

The other claims of the value bind are consumed by `router.slots`, as in Rust, where the slots
reader takes the outer claims and the summed gather claim and the value bind hands on only the
store's `delta_claim`. The seam proof recovers them from the input claims of `router.slots`: the
outer values from its value claim, and the summed gather claim from its gathers' claim
(`GatherPolys.holds_iff`), or, with no family, from the empty gather sum
(`Zicclsm.valueBindOutputAcc_start_claimed`).

## Main definitions

* `zicclsmFrontInput`: the input claims of `router.slots`, the outer point and values that the
  value bind passes on (`Zicclsm.ValueBindOutput.claims`) beside its output.
* `zicclsmStoreIncrementClaim`: the store increment claim on the store family's draws.
* `ZicclsmFrontOutput`: the output of the front, the output of `router.slots` and the store
  family's draws.
* `outerToSlotsZicclsm`: the three stages as one block, one `run` line each.
* `outerToSlotsZicclsmTranscript`: its transcript, the three stages' transcripts in order.

## Main statements

* `outerToSlotsZicclsm_eq_bind`: the block is the three stages' scripts bound in order.
* `eval_outerToSlotsZicclsm`: the verifier's checks in transcript order, those of
  `spartan.outer` and of the value bind written out.
* `outerToSlotsZicclsm_cert`: the three stages are certified, from a vanishing lane residual,
  true value identities and zero data side polynomials to the claims of `router.slots` and the
  store increment claim on the output field `storeIncrement`, under the degree premise `deg` on
  the data side family, on which the slot sum-check error depends.
* `outerToSlotsZicclsm_errBound`: its error is `(4t + 61 + valueBindNumerator) / |F|`.

## References

* `crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:223-243`: the value bind runs
  after the outer stream.
* `crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs:192-223`: the slots are read after
  it.
* `crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs:199-208`: the value bind hands on the
  store's `delta_claim`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive (OracleBundle OracleProtocolSpec)
open BinaryJoltQed.Protocol
open BinaryJoltQed.Protocol.EvalContext (mleAt)
open BinaryJoltQed.Verifier.Transcript (F128)
open scoped ENNReal Interactive.Choreo.ProtocolNotation

variable {O : OracleBundle}

/-! ## The seam from the value bind to `router.slots` -/

namespace Zicclsm

variable {X : Type} (TL : (m : ℕ) → O.Data → Fin (3 + 0) → Fin (2 ^ (m + 6)) → F128)
  (TS : (m : ℕ) → O.Data → Fin (3 + 1) → Fin (2 ^ (m + 7)) → F128)

/-- **The claims after the value bind, split**: the summed gather claim, the claims before the
value bind apart from their gather sum, and the store increment claim. -/
theorem valueBindOutputAcc_holds_iff (A : GatherSumClaims O X) {occ : ZicclsmOccupancy}
    (y : ValueBindOutput X occ) (d : O.Data) :
    (valueBindOutputAcc A TL TS occ).Holds y d ↔
      ((valueBindOutputAcc A TL TS occ).claimed y = (valueBindOutputAcc A TL TS occ).actual y d) ∧
        A.rest y.claims d ∧ ValueBindDeltaHolds TS y d :=
  Iff.rfl

/-- **With no declared family the summed gather claim holds**: the value bind starts from an empty
gather sum and adds nothing. -/
theorem valueBindOutputAcc_start_claimed (Pre : X → O.Data → Prop) {occ : ZicclsmOccupancy}
    (hl : occ.load = none) (hs : occ.store = none) (y : ValueBindOutput X occ) (d : O.Data) :
    (valueBindOutputAcc (GatherSumClaims.start Pre) TL TS occ).claimed y =
      (valueBindOutputAcc (GatherSumClaims.start Pre) TL TS occ).actual y d := by
  obtain ⟨load, store⟩ := occ
  dsimp only at hl hs
  subst hl hs
  simp only [valueBindOutputAcc, ValueBindOutput.gatherSum, GatherSumClaims.start, IfDeclared.elim,
    add_zero]

end Zicclsm

open Zicclsm (ValueBindOutput GatherSumClaims GatherPolys FamilyCells)

/-- **The input claims of `router.slots`** under the value bind's claims `y`: the outer point and
values that the value bind passes on, and `y` itself for the gathers. -/
def zicclsmFrontInput {t : ℕ} {occ : ZicclsmOccupancy}
    (y : ValueBindOutput (LaneOuterOutput t) occ) :
    SlotsPrefixInput t (ValueBindOutput (LaneOuterOutput t) occ) :=
  ⟨y.claims.ρ₁, y.claims.r₁, y.claims.values, y⟩

variable {ι : Type} (dataSide : O.Data → ι → MvPolynomial (Fin 17) F128)

/-! ## The three stages -/

variable (adm : ZicclsmAdmitted) (view : TableView adm.layout O)
  (bitsOf : O.Data → adm.layout.BitTable)

/-- The claims after the value bind of the admitted instance's declared families. -/
abbrev ZicclsmFrontOut : Type :=
  ValueBindOutput (LaneOuterOutput adm.layout.logT) adm.occupancy

/-- The value bind's claims at the start: the outer claims, with an empty gather sum. -/
def zicclsmValueBindStart : GatherSumClaims O (LaneOuterOutput adm.layout.logT) :=
  GatherSumClaims.start (spartanOuterZicclsmStage adm view bitsOf).Post

/-- The value bind's claims after the declared families. -/
def zicclsmValueBindClaims : GatherSumClaims O (ZicclsmFrontOut adm) :=
  Zicclsm.valueBindOutputAcc (zicclsmValueBindStart adm view bitsOf)
    (Zicclsm.loadValueTables adm view bitsOf) (Zicclsm.storeValueTables adm view bitsOf)
    adm.occupancy

/-- The store family's point, fields and coefficients after the value bind, when it is declared.
-/
abbrev ZicclsmStoreDraws : Type :=
  Zicclsm.IfDeclared (fun m => Zicclsm.ValueDraws (m + 7) 1) adm.occupancy.store

/-- **The store increment claim**: with a declared store family, its increment field `v₃` is the
true reading `T̃₃(z_S)` of its increment table at its value point `z_S`; with none, no claim. On
the value bind's output `v` it is `Zicclsm.ValueBindDeltaHolds` at `v.store`. Rust pushes it as
the store's committed `delta_claim`
(`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs:199-208`), which no stage of the front
reads. -/
def zicclsmStoreIncrementClaim (store : ZicclsmStoreDraws adm) (d : O.Data) : Prop :=
  Zicclsm.IfDeclared.elim True
    (fun m f => f.IncrementTrue (Zicclsm.storeValueTables adm view bitsOf m) d)
    adm.occupancy.store store

/-- **The output claims of the front up to `router.slots`**: the output claims of `router.slots`,
and the store family's draws, whose increment field the store increment claim is about
(`zicclsmStoreIncrementClaim`). `router.slots` does not read the store increment: Rust keeps it
with the straddle registrations and hands it to `reduce.cycles`
(`crates/binary-jolt-verifier/src/verifier/reduce.rs:48`). -/
structure ZicclsmFrontOutput where
  /-- The output claims of `router.slots`. -/
  slots : ZicclsmSlotsOutput adm.layout.logT (ZicclsmFrontOut adm) adm.occupancy.any
  /-- The store family's draws, for the store increment claim. -/
  storeIncrement : ZicclsmStoreDraws adm

variable
  (loadCellMap : (m : ℕ) → FamilyCells O (m + 6) 0 (Zicclsm.loadValueTables adm view bitsOf m))
  (storeCellMap : (m : ℕ) → FamilyCells O (m + 7) 1 (Zicclsm.storeValueTables adm view bitsOf m))

/-- The gather polynomials after the declared families. -/
def zicclsmFrontPolys : GatherPolys (zicclsmValueBindClaims adm view bitsOf) :=
  Zicclsm.valueBindPolys _ _ (GatherPolys.start _) loadCellMap storeCellMap adm.occupancy

variable (deg : ∀ d i j, (dataSide d i).degreeOf j ≤ 2)

/-- `spartan.outer` of the mask-2 verifier. -/
local notation "outerZ" => spartanOuterZicclsmStage adm view bitsOf

/-- The value bind of the admitted instance's declared families. -/
local notation "bindZ" => Zicclsm.straddleValueBindStage (zicclsmValueBindStart adm view bitsOf)
  (Zicclsm.loadValueTables adm view bitsOf) (Zicclsm.storeValueTables adm view bitsOf)
  adm.occupancy

/-- `router.slots` with the gathers of the cells and the data side family. -/
local notation "slotsZ" => routerSlotsZicclsmStage adm view bitsOf
  (Zicclsm.GatherPolys.slotGathers (zicclsmFrontPolys adm view bitsOf loadCellMap storeCellMap))
  (fun _ => dataSide) fun _ => deg

/-- **The messages and challenges of the front up to `router.slots`**: those of `spartan.outer`,
the value bind and `router.slots`, in transcript order, and the empty output line. -/
abbrev outerToSlotsZicclsmSpec : OracleProtocolSpec :=
  (outerZ).spec.append fun _ => (bindZ).spec.append fun _ => (slotsZ).specThenOutput

/-- **The front of the `RV64I_Zicclsm` verifier up to `router.slots`**, one `run` line per stage
(module docstring, "The block"): `spartan.outer` on the empty input, the value bind on the outer
claims `y`, and `router.slots` on the outer point and values and the summed gather claim of the
value bind's output `v` (`zicclsmFrontInput v`), with the gathers of the field tables' cells and
the data side family. It outputs the output `s` of `router.slots` and the store family's draws
`v.store` of the value bind. Its input claims are that the mask-2 lane residual vanishes, that
every declared family's value identity holds and that every data side polynomial is zero; its
output claims are those of `router.slots` (the folds at the slot point `x`, the data side
polynomials vanishing at `x` and, with a straddle family, the pending straddle claims) and the
store increment claim. Each challenge is charged by the stage that draws it. -/
def outerToSlotsZicclsm : Stage O SpartanOuterInput (ZicclsmFrontOutput adm) where
  spec := outerToSlotsZicclsmSpec dataSide adm view bitsOf loadCellMap storeCellMap deg
  script :=
    protocol
      input x
      run y ← fun _ => (outerZ).script x
      run v ← fun _ => (bindZ).script y
      run s, oracles o ← fun _ => (slotsZ).script (zicclsmFrontInput v)
      output (ZicclsmFrontOutput.mk s v.store), oracles o
  Pre x d := (outerZ).Pre x d ∧
    Zicclsm.StraddleValuesHold (Zicclsm.loadValueTables adm view bitsOf)
      (Zicclsm.storeValueTables adm view bitsOf) adm.occupancy d ∧
    ∀ i, dataSide d i = 0
  Post z d :=
    (slotsZ).Post z.slots d ∧ zicclsmStoreIncrementClaim adm view bitsOf z.storeIncrement d
  err := (outerZ).errThen <| (bindZ).errThen (slotsZ).errThenOutput
  errBound := (outerZ).errBound + (bindZ).errBound + (slotsZ).errBound

/-- **The front up to `router.slots` is three `run` lines and the output line**, by definition:
each stage's script followed by the rest of the block at its output. -/
theorem outerToSlotsZicclsm_eq_bind (x : SpartanOuterInput) :
    (outerToSlotsZicclsm dataSide adm view bitsOf loadCellMap storeCellMap deg).script x =
      ((outerZ).script x).bind fun y =>
      ((bindZ).script y).bind fun v =>
      ((slotsZ).script (zicclsmFrontInput v)).bind fun s =>
      outputLine (ZicclsmFrontOutput.mk s v.store) :=
  rfl

/-- **The error of the front** is `(4t + 61 + valueBindNumerator) / |F|`: `(4t + 25) / |F|` for
`spartan.outer`, `valueBindNumerator / |F|` for the value bind and `36 / |F|` for `router.slots`. -/
theorem outerToSlotsZicclsm_errBound :
    (outerToSlotsZicclsm dataSide adm view bitsOf loadCellMap storeCellMap deg).errBound =
      (4 * adm.layout.logT + 61 + adm.occupancy.valueBindNumerator : ℝ≥0∞) / Fintype.card F128 := by
  dsimp only [outerToSlotsZicclsm]
  rw [spartanOuterZicclsmStage_errBound, Zicclsm.straddleValueBindStage_errBound,
    routerSlotsZicclsmStage_errBound, ENNReal.div_add_div_same, ENNReal.div_add_div_same]
  congr 1
  ring

/-- **The seam from `spartan.outer` to the value bind**: the value bind's input claims are the
outer claims, with an empty gather sum, and the value identities of the declared families. -/
theorem zicclsmFront_valueBind_pre (y : LaneOuterOutput adm.layout.logT) (d : O.Data) :
    (Zicclsm.straddleValueBindStage (zicclsmValueBindStart adm view bitsOf)
        (Zicclsm.loadValueTables adm view bitsOf) (Zicclsm.storeValueTables adm view bitsOf)
        adm.occupancy).Pre y d ↔
      (spartanOuterZicclsmStage adm view bitsOf).Post y d ∧
        Zicclsm.StraddleValuesHold (Zicclsm.loadValueTables adm view bitsOf)
          (Zicclsm.storeValueTables adm view bitsOf) adm.occupancy d := by
  rw [Zicclsm.straddleValueBindStage_pre]
  exact ⟨fun h => ⟨h.1.2, h.2⟩, fun h => ⟨⟨rfl, h.1⟩, h.2⟩⟩

/-- **The seam from the value bind to `router.slots`**: the value bind's claims and the zero data
side claims are the input claims of `router.slots` at `zicclsmFrontInput v` and the store increment
claim at `v.store`. The outer values are the value claim of `router.slots`; the summed gather
claim is its gathers' input claim by the construction of the gathers (`GatherPolys.holds_iff`),
or, with no family, the empty gather sum (`Zicclsm.valueBindOutputAcc_start_claimed`); the data
side claims are its side claims. -/
theorem zicclsmFront_slots_pre (v : ZicclsmFrontOut adm) (d : O.Data) :
    (Zicclsm.straddleValueBindStage (zicclsmValueBindStart adm view bitsOf)
        (Zicclsm.loadValueTables adm view bitsOf) (Zicclsm.storeValueTables adm view bitsOf)
        adm.occupancy).Post v d ∧ (∀ i, dataSide d i = 0) ↔
      (routerSlotsZicclsmStage adm view bitsOf (zicclsmFrontPolys adm view bitsOf loadCellMap
          storeCellMap).slotGathers (fun _ => dataSide) fun _ => deg).Pre (zicclsmFrontInput v) d ∧
        zicclsmStoreIncrementClaim adm view bitsOf v.store d := by
  rw [Zicclsm.straddleValueBindStage_post]
  unfold routerSlotsZicclsmStage
  cases h : adm.occupancy.any
  · dsimp only [routerSlotsZicclsmForm, Stage.mapOut, routerSlotsOrdinaryStage, Stage.seq,
      slotsPrefixDraw, drawStage]
    rw [Zicclsm.valueBindOutputAcc_holds_iff]
    obtain ⟨hl, hs⟩ := adm.records_eq_none_of_any_eq_false h
    exact ⟨fun h => ⟨⟨h.1.2.1, h.2⟩, h.1.2.2⟩, fun h =>
      ⟨⟨Zicclsm.valueBindOutputAcc_start_claimed _ _ _ hl hs v d, h.1.1, h.2⟩, h.1.2⟩⟩
  · dsimp only [routerSlotsZicclsmForm, Stage.mapOut, prefixRouterSlotsSideStage, Stage.seq,
      slotsPrefixDraw, drawStage]
    rw [ZicclsmSlotGathers.toSlotsGathers_holds, GatherPolys.holds_iff,
      Zicclsm.valueBindOutputAcc_holds_iff]
    exact ⟨fun h => ⟨⟨h.1.2.1, h.1.1, h.2⟩, h.1.2.2⟩, fun h => ⟨⟨h.1.2.1, h.1.1, h.2⟩, h.1.2.2⟩⟩

/-- **The front of the `RV64I_Zicclsm` verifier up to `router.slots` is certified**, with the
error `(4t + 61 + valueBindNumerator) / |F|` (`outerToSlotsZicclsm_errBound`), for every occupancy,
every cell map of the field tables and every data side family `dataSide`, under the premise `deg`
that each data side polynomial has degree at most two in each slot variable. The slot sum-check is
priced at that degree, so the error depends on `deg`; no other premise remains.

The certificate is over the abstract admission `adm` and the supplied table readings. The bit
table `bitsOf` is a parameter independent of the trace view `view`, and the statement holds for
every such pair; the full verifier ties the two by `LayoutTableAgrees` (`rv64iZicclsm_cert`).
Nor does it assume that the placement is the allocator's (`ZicclsmAdmitted.PlacementAllocated`),
or that the committed cells of the placed rectangles are bits (`TableAgreesZicclsm`).

The proof runs the block one line at a time (`Stage.Cert.bindScope`, `Stage.Cert.bindComplete`);
the seams are exact (`zicclsmFront_valueBind_pre`, `zicclsmFront_slots_pre`). -/
theorem outerToSlotsZicclsm_cert :
    (outerToSlotsZicclsm dataSide adm view bitsOf loadCellMap storeCellMap deg).Cert := by
  have cO := spartanOuterZicclsmStage_cert adm view bitsOf
  have cV := Zicclsm.straddleValueBindStage_cert (zicclsmValueBindStart adm view bitsOf)
    (Zicclsm.loadValueTables adm view bitsOf) (Zicclsm.storeValueTables adm view bitsOf)
    adm.occupancy
  have cS := routerSlotsZicclsmStage_cert adm view bitsOf
    (zicclsmFrontPolys adm view bitsOf loadCellMap storeCellMap).slotGathers (fun _ => dataSide)
    fun _ => deg
  have hV := zicclsmFront_valueBind_pre adm view bitsOf
  have hS := zicclsmFront_slots_pre dataSide adm view bitsOf loadCellMap storeCellMap deg
  refine Stage.Cert.of_inputs (fun x d tr => ?_) (fun x d pre => ?_) (fun x d => ?_)
    fun path => ?_
  · exact eval_bind_keeps (cO.keeps x d) (fun _ => eval_bind_keeps (cV.keeps _ d) fun _ =>
      eval_bind_keeps (cS.keeps _ d) fun _ _ => rfl) tr
  · obtain ⟨outer, values, data⟩ := pre
    exact cO.bindComplete outer fun y h₁ => cV.bindComplete ((hV y d).mpr ⟨h₁, values⟩)
      fun v h₂ => cS.bindComplete ((hS v d).mp ⟨h₂, data⟩).1 fun _ h₃ =>
        completeAt_output ⟨rfl, h₃, ((hS v d).mp ⟨h₂, data⟩).2⟩
  · refine cO.bindScope
      (frame := Zicclsm.StraddleValuesHold (Zicclsm.loadValueTables adm view bitsOf)
        (Zicclsm.storeValueTables adm view bitsOf) adm.occupancy d ∧ ∀ i, dataSide d i = 0)
      (fun h => h) fun y => ?_
    refine cV.bindScope (frame := ∀ i, dataSide d i = 0)
      (fun ⟨h, data⟩ => ⟨((hV y d).mp h).1, ((hV y d).mp h).2, data⟩) fun v => ?_
    exact cS.bindScope (frame := zicclsmStoreIncrementClaim adm view bitsOf v.store d)
      (fun h => (hS v d).mpr h) fun _ => soundAt_output id
  · exact (cO.sum_errThen_le (cV.sum_errThen_le cS.sum_errThenOutput_le) path).trans_eq
      (by simp only [outerToSlotsZicclsm, add_assoc])

open Interactive in
/-- **The transcript of the front up to `router.slots`**: the transcripts of the three stages in
order, and the empty transcript of the output line. -/
def outerToSlotsZicclsmTranscript (trOuter : OracleTranscript (outerZ).spec)
    (trBind : OracleTranscript (bindZ).spec) (trSlots : OracleTranscript (slotsZ).spec) :
    OracleTranscript
      (outerToSlotsZicclsmSpec dataSide adm view bitsOf loadCellMap storeCellMap deg) :=
  Generic.Transcript.append _ (fun _ => _) trOuter <|
  Generic.Transcript.append _ (fun _ => _) trBind <|
  Generic.Transcript.append _ (fun _ => _) trSlots ⟨⟩

open Interactive in
/-- **The verifier's checks of the front up to `router.slots`**, one `run` line at a time in
transcript order.

1. `spartan.outer` (`eval_laneOuter`): on the draws `τ`, `β`, the rounds and the sent values
   `az`, `bz`, `cz`, the round checks of the rounds decoded from the claim `0`, which give the
   point `r`, then the terminal check `v' = β · eq(τ, r) · (az · bz + cz)`. The output point is
   `ρ₁ = r_{0..5}`, `r₁ = r_{6..}`.
2. The value bind (`Zicclsm.eval_straddleValueBind`): for each declared family, loads first, the
   check `∑_i v_i = 0` on the sent fields (`Zicclsm.straddleValueBindChecks`); its output is the
   outer output with each family's point, fields and coefficients.
3. `router.slots`: the checks of the stage in the form of the admitted instance, on the input
   `zicclsmFrontInput` of the value bind's output. Its transcript and output types depend on
   whether a straddle family is declared, so for a general instance they stay as the stage's
   checks; `eval_routerSlotsOrdinary` and `eval_prefixRouterSlotsSide` write them out in each
   form.

The block outputs the output of `router.slots` and the store family's draws `store`, and keeps
the committed data.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:223-243` (the value bind between
`spartan.outer` and `router.slots`). -/
theorem eval_outerToSlotsZicclsm (x : SpartanOuterInput) (d : O.Data)
    (τ : Fin (6 + adm.layout.logT) → F128) (β : Unit → F128)
    (rounds : OracleTranscript
      (laneOuterBatch adm.layout.logT (zicclsmOuterWitness adm view bitsOf)).roundsSpec)
    (sent : SpartanOuterValues)
    (load : Zicclsm.IfDeclared (fun m => Zicclsm.ValueDraws (m + 6) 0) adm.occupancy.load)
    (store : Zicclsm.IfDeclared (fun m => Zicclsm.ValueDraws (m + 7) 1) adm.occupancy.store)
    (trSlots : OracleTranscript (slotsZ).spec) :
    ((outerToSlotsZicclsm dataSide adm view bitsOf loadCellMap storeCellMap deg).script x).eval d
        (outerToSlotsZicclsmTranscript dataSide adm view bitsOf loadCellMap storeCellMap deg
          (laneOuterTranscript adm.layout.logT (zicclsmOuterWitness adm view bitsOf)
            τ β rounds sent)
          (Zicclsm.straddleValueBindTranscript (zicclsmValueBindStart adm view bitsOf)
            (Zicclsm.loadValueTables adm view bitsOf) (Zicclsm.storeValueTables adm view bitsOf)
            adm.occupancy load store)
          trSlots) =
      -- `spartan.outer`: rounds from the claim 0 to the point `r`, then `az`, `bz`, `cz`
      let B := laneOuterBatch adm.layout.logT (zicclsmOuterWitness adm view bitsOf)
      let tr := B.decode 0 rounds
      let r := B.point tr
      let outer : LaneOuterOutput adm.layout.logT :=
        ⟨fun i => r (Fin.castAdd adm.layout.logT i), fun i => r (Fin.natAdd 6 i), sent⟩
      -- the value bind: one zero-sum check per declared family
      let bind : ZicclsmFrontOut adm := ⟨outer, load, store⟩
      -- `router.slots`, in the form of the admitted instance
      let slots := ((slotsZ).script (zicclsmFrontInput bind)).eval d trSlots
      ((B.roundChecks 0 tr ++
          [⟨"terminal", decide (B.finalValue 0 tr =
            β () * (eq τ r * (sent.az * sent.bz + sent.cz)))⟩]) ++
        (Zicclsm.straddleValueBindChecks adm.occupancy load store ++ slots.1),
        ZicclsmFrontOutput.mk slots.2.1 store, d) := by
  rw [outerToSlotsZicclsm_eq_bind]
  unfold outerToSlotsZicclsmTranscript
  exact eval_run_of
    (eval_laneOuter adm.layout.logT (zicclsmOuterWitness adm view bitsOf) x d τ β rounds sent)
    (eval_run_of (Zicclsm.eval_straddleValueBind _ _ _ adm.occupancy _ d load store)
      ((Stage.Cert.eval_bind (routerSlotsZicclsmStage_cert adm view bitsOf _ _ _) _ _ d trSlots
        _).trans (Prod.ext (List.append_nil _) rfl)))

end BinaryJoltQed.Piop.Stages
