import BinaryJoltQed.Piop.Stages.Zicclsm.Port.Tiles
import BinaryJoltQed.Piop.Stages.Zicclsm.Port.Twins

/-!
# The bounds carries of the port members read the top digit cells

The tail's port member `PortBounds` multiplies, for each declared family, the carry factors of
the base pointer plus one: the generate read of digit zero and the propagate reads of the digits
above it
(`crates/binary-jolt-verifier/src/stages/link/pointer/scalar.rs::ScalarPlan::carry_factors`,
lines 206-219). Each factor is a linear read of one column of the committed digit cells of its
digit, the column of the digit's top value: Rust builds its weight vector with a single one at
that column (`crates/binary-jolt-verifier/src/stages/link/pointer/scalar.rs:109-135`).

`BoundsCarriesReadTopCells` states this link at the level of the tables, at every port point and
every committed data. This file derives it from a statement about the chunk reads and their
weights alone (`ZicclsmBoundsCarryReads`): the carries form one product over the base digits,
each factor reads no coordinate of a batch point, and its weights at a live record are the
indicator of the committed cell of the top value of its digit. The weights then read that cell
whatever the port points and the data (`SizedTable.cellValue_eq_sum`).

## Main definitions

* `ZicclsmBoundsCarryReads`: the bounds carries are the top-value reads of the base digits, as
  weights of their committed chunks.

## Main statements

* `boundsCarriesReadTopCells_of_carryReads`: these weights make the bounds carries read the
  committed top cells, at every port point and every committed data.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive (OracleBundle)
open BinaryJoltQed.Protocol
open BinaryJoltQed.Piop.Straddle (Family)
open BinaryJoltQed.Verifier.Transcript (F128)
open StraddlePort

variable (adm : ZicclsmAdmitted) {O : OracleBundle} (view : TableView adm.memoryView O)
  {counts : DrawCounts} (G : Geometry adm.occupancy counts) (K : ZicclsmChunkKeys G adm.layout.logT)
  (ν : (s : OccupiedSlot adm.occupancy) → K.Key s → (w : ℕ) → Fin (2 ^ 1) →
    Fin (2 ^ adm.occupancy.dim s.1) → Fin (2 ^ w) → Fin (2 ^ adm.layout.logT) →
    Fin (256 * 2 ^ view.logCommittedSheets) → F128)

/-- **The bounds carries are the top-value reads of the base digits** (unproved for the pointer
plan, whose Lean model does not exist yet). For every declared family, the carries of its
`PortBounds` member are one product over the base digits, the final carry of the base pointer
plus one
(`crates/binary-jolt-verifier/src/stages/link/pointer/scalar.rs::ScalarPlan::carry_factors`,
lines 206-219). The factor of digit `i` reads no coordinate of a batch point, and at every live
record `g` the weights of its committed chunk are the indicator of the committed cell of block
zero of digit `i` of the record's base pointer, the cell of the digit's top value: Rust's carry
read is the digit read whose weight vector has a single one, at the column of the top value
(`crates/binary-jolt-verifier/src/stages/link/pointer/scalar.rs:109-135`). This is a statement
about the geometry `G`, the chunk reads `K` and their weights `ν`, not about the committed
data. -/
def ZicclsmBoundsCarryReads : Prop :=
  ∀ family (h : (adm.occupancy.records family).isSome = true),
    ∃ k f, (G.shape (adm.occupancy.familySlot family h)).carries = [⟨k, f⟩] ∧
      k.val = (straddleDigitWidths adm.layout.logKRam).length ∧
      ∀ i, K.width (adm.occupancy.familySlot family h) (f i) = 0 ∧
        ∀ g : Fin (2 ^ adm.occupancy.dim (adm.occupancy.familySlot family h).1),
          g.val < (adm.census family).live → ∀ j z,
            ν (adm.occupancy.familySlot family h) (K.key _ (f i)) 0 0 g 0 j z =
              if view.cellIndex (straddleRecordCell adm family g.val (.base i.val 0) 0 0) =
                some (j, z) then 1 else 0

variable {adm view G K ν}

/-- **A chunk read of no coordinate reads its weights at digit zero**: with no coordinate of a
batch point, the equality kernel of the field's weights is one, so the field's cells are the
weights of its committed chunk at the only digit. -/
theorem zicclsmChunkCells_of_width_eq_zero (q : ZicclsmPortPoints adm.memoryView)
    {s : OccupiedSlot adm.occupancy} {f : G.Field s} (hw : K.width s f = 0) :
    zicclsmChunkCells view G K.toZicclsmChunkReads (zicclsmKeyedWeights K ν) q s f =
      fun i k j z => ν s (K.key s f) 0 i k 0 j z := by
  have hD : (⟨K.width s f, K.coord s f⟩ : (w : ℕ) × (Fin w → Fin adm.layout.logT)) =
      ⟨0, Fin.elim0⟩ := by
    exact (show ∀ (w : ℕ) (c : Fin w → Fin adm.layout.logT), w = 0 →
        (⟨w, c⟩ : (w : ℕ) × (Fin w → Fin adm.layout.logT)) = ⟨0, Fin.elim0⟩ by
      rintro w c rfl
      exact congrArg _ (funext fun x => x.elim0)) _ _ hw
  rw [zicclsmChunkCells_keyed, hD]
  funext i k j z
  simp only [zicclsmKeyedCells, eq, Finset.univ_eq_empty, Finset.prod_empty, one_mul]
  exact Finset.sum_eq_single 0 (fun b _ hb => (hb (Fin.ext (Nat.lt_one_iff.mp b.isLt))).elim)
    fun h => (h (Finset.mem_univ _)).elim

/-- **Rust's carry reads make the bounds carries read the committed top cells**, at every port
point `q` and every committed data `d`: the weights of each carry factor are the indicator of
its top cell, so the factor's table at a live record is that cell's committed value
(`SizedTable.cellValue_eq_sum`). -/
theorem boundsCarriesReadTopCells_of_carryReads (reads : ZicclsmBoundsCarryReads adm view G K ν)
    (q : ZicclsmPortPoints adm.memoryView) (d : O.Data) :
    BoundsCarriesReadTopCells adm G
      (zicclsmPortTable view G
        (zicclsmChunkCells view G K.toZicclsmChunkReads (zicclsmKeyedWeights K ν)) q)
      view d := by
  intro family h
  obtain ⟨k, f, hc, hk, hf⟩ := reads family h
  refine ⟨k, f, hc, hk, fun g hg i => ?_⟩
  obtain ⟨hw, hν⟩ := hf i
  simp only [zicclsmPortTable, zicclsmChunkCells_of_width_eq_zero q hw, hν g hg,
    SizedTable.cellValue_eq_sum]

end BinaryJoltQed.Piop.Stages
