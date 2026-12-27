import BinaryJoltQed.Piop.Stages.Zicclsm.Port.CarryKeys
import BinaryJoltQed.Piop.Stages.Zicclsm.Port.PointersCube
import BinaryJoltQed.Piop.Stages.Zicclsm.Sail.CarryReads

/-!
# The bounds carries of the Zicclsm port geometry

`ZicclsmBoundsCarryReads` asks that the carries of each family's `PortBounds` member form one
product over the base digits, that each carry read no coordinate of a batch point, and that the
weights of each carry's committed chunk at a live record be the indicator of the committed cell
of its digit's top value. The Zicclsm port geometry `zicclsmGeometry` meets the first two by
construction: its carries are the one product over the base digits, and each carry is its own
committed chunk of width zero (`zicclsmChunkKeys`). This module reduces the statement to the
third, a property of the weights alone (`ZicclsmCarryWeightsReadTopCells`): Rust's carry read of
digit `i` is the digit read whose weight vector has a single one, at the column of the digit's
top value (`crates/binary-jolt-verifier/src/stages/link/pointer/scalar.rs:109-142`).

The weights of a carry chunk are those of Rust's carry read on the committed cells: the read
`StraddlePointer.carryTopRead` puts its weight on the base-pointer cells of each live record, and
the weight of a committed cell is the sum of the weights of the record cells placed there
(`straddleBaseReadWeights`). The top value of a digit of width $k \ge 1$ is the one value of block
zero, so these weights are the top-cell indicators and the bounds carries hold with no premise.

## Main definitions

* `ZicclsmCarryWeightsReadTopCells`: the weights of each carry are the indicator of the committed
  top cell of its digit.
* `straddleBaseReadWeights`: the committed-cell weights of a read of a record's base pointer.
* `zicclsmCarryKeyedWeights`: chunk weights whose carry chunks carry Rust's carry reads.

## Main statements

* `zicclsmBoundsCarryReads_of_topCells`: these weights give `ZicclsmBoundsCarryReads` for the
  Zicclsm port geometry and its committed chunks.
* `straddleBaseReadWeights_carryTopRead`: the committed weights of the carry read of a digit are
  the indicator of its top cell.
* `zicclsmBoundsCarryReads_keyed`: with the carry reads as weights, `ZicclsmBoundsCarryReads`
  holds at the Zicclsm port geometry.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive (OracleBundle)
open BinaryJoltQed.Protocol
open BinaryJoltQed.Verifier.Transcript (F128)
open BinaryJoltQed.Piop.Straddle (Family)
open StraddlePort StraddlePointer ZicclsmField

variable (adm : ZicclsmAdmitted) {O : OracleBundle} (view : TableView adm.memoryView O)
  (ν : (s : OccupiedSlot adm.occupancy) → (zicclsmChunkKeys adm).Key s → (w : ℕ) →
    Fin (2 ^ 1) → Fin (2 ^ adm.occupancy.dim s.1) → Fin (2 ^ w) →
    Fin (2 ^ adm.layout.logT) → Fin (256 * 2 ^ view.logCommittedSheets) → F128)

/-- **The weights of each carry are the indicator of the committed top cell of its digit.** For
every declared family, every base digit `i` and every live record `g`, the weights of the
committed chunk of carry `i` at `g` are one at the committed cell of block zero of digit `i` of
the record's base pointer and zero elsewhere. Rust's generate read of digit zero and propagate
read of each digit above it are digit reads whose weight vector has a single one, at the column
of the digit's top value (`crates/binary-jolt-verifier/src/stages/link/pointer/scalar.rs:109-142`,
with one lane bit, where the addend of digit zero is one and the others are zero). This is a
statement about the weights `ν`, not about the committed data. -/
def ZicclsmCarryWeightsReadTopCells : Prop :=
  ∀ family (h : (adm.occupancy.records family).isSome = true)
    (i : Fin (zicclsmBaseRest adm + 1))
    (g : Fin (2 ^ adm.occupancy.dim (adm.occupancy.familySlot family h).1)),
    g.val < (adm.census family).live → ∀ j z,
      ν (adm.occupancy.familySlot family h) ((zicclsmChunkKeys adm).key _ (carry i)) 0 0 g 0 j z =
        if view.cellIndex (straddleRecordCell adm family g.val (.base i.val 0) 0 0) =
          some (j, z) then 1 else 0

variable {adm view ν}

/-- **The bounds carries of the Zicclsm port geometry read the top digit cells**: the carries of
each family form the one product over the base digits, each carry is a committed chunk of width
zero, and weights that are the top-cell indicators give `ZicclsmBoundsCarryReads`
(`crates/binary-jolt-verifier/src/stages/link/pointer/scalar.rs:206-219`,
`crates/binary-jolt-verifier/src/stages/link/pointer/scalar.rs:109-142`). -/
theorem zicclsmBoundsCarryReads_of_topCells (hν : ZicclsmCarryWeightsReadTopCells adm view ν) :
    ZicclsmBoundsCarryReads adm view (zicclsmGeometry adm) (zicclsmChunkKeys adm) ν :=
  fun family h => ⟨⟨zicclsmBaseRest adm + 1, Nat.lt_succ_self _⟩, carry, rfl,
    zicclsmBaseRest_add_one, fun i => ⟨rfl, hν family h i⟩⟩

/-! ## The carry reads as weights -/

/-- **Only the top value of a digit meets the carry read**: a cell of block `logBlock` of a digit
of width $k$ holds the value $2^k - 2^{\ell+1} + h + 1$, which is $2^k - 1$ only in block zero,
so the carry read of digit `chunk` gives every other cell weight zero. -/
theorem carryTopRead_weight_eq_zero {widths : List ℕ} {chunk d logBlock h : ℕ}
    (hl : logBlock < widths.getD d 0) (hh : h < 2 ^ logBlock)
    (hne : ¬(d = chunk ∧ logBlock = 0)) :
    (carryTopRead widths chunk).weight d (indicatorValue (widths.getD d 0) logBlock h) = 0 := by
  refine ite_eq_right fun ⟨hd, hv⟩ => hne ⟨hd, ?_⟩
  subst hd
  have hle : 2 ^ (logBlock + 1) ≤ 2 ^ widths.getD d 0 := Nat.pow_le_pow_right two_pos hl
  rw [indicatorValue] at hv
  rcases Nat.eq_zero_or_pos logBlock with h0 | hpos
  · exact h0
  · have h2 : 2 ≤ 2 ^ logBlock := Nat.le_self_pow (Nat.pos_iff_ne_zero.mp hpos) 2
    rw [Nat.pow_succ] at hle hv
    omega

/-- **The carry read of digit `chunk` weights the top value one**: on a digit of width $k \ge 1$
the single cell of block zero holds $2^k - 1$. -/
theorem carryTopRead_weight_top {widths : List ℕ} {chunk : ℕ} (hk : 0 < widths.getD chunk 0) :
    (carryTopRead widths chunk).weight chunk (indicatorValue (widths.getD chunk 0) 0 0) = 1 := by
  have h2 : 2 ^ 1 ≤ 2 ^ widths.getD chunk 0 := Nat.pow_le_pow_right two_pos hk
  refine ite_eq_left ⟨rfl, ?_⟩
  rw [indicatorValue]
  omega

variable (adm view)

/-- **The committed-cell weights of a read of a record's base pointer**: the weight of committed
cell `(j, z)` is the sum of the read's weights on the base-pointer cells of rank `g` of `family`
placed at `(j, z)`. A cell of block `logBlock` of digit `d` holds the value
`indicatorValue k logBlock h`, so the weighted sum of the committed data is the read's value on
the record less its public constant. Rust stores a digit read as its weight vector on the
digit's columns (`crates/binary-jolt-verifier/src/stages/link/pointer.rs:78-104`). -/
def straddleBaseReadWeights (family : Family) (g : ℕ) (read : AffineRead)
    (j : Fin (2 ^ adm.layout.logT)) (z : Fin (256 * 2 ^ view.logCommittedSheets)) : F128 :=
  ∑ d ∈ Finset.range (zicclsmBaseWidths adm).length,
    ∑ logBlock ∈ Finset.range ((zicclsmBaseWidths adm).getD d 0),
      ∑ h ∈ Finset.range (2 ^ logBlock),
      if view.cellIndex (straddleRecordCell adm family g (.base d logBlock) logBlock h) =
          some (j, z) then
        read.weight d (indicatorValue ((zicclsmBaseWidths adm).getD d 0) logBlock h)
      else 0

/-- **The chunk weights with Rust's carry reads**: the committed chunk of carry `i` of a slot's
family carries, at every lane and every digit, the committed weights of the carry read of base
digit `i` at each record; every other chunk keeps the weights `ν₀`. Rust's bounds plan of the
two-word straddle port adds one to the base pointer, so digit zero has a generate read and every
digit above it a propagate read, each with a single one at the column of the digit's top value
(`crates/binary-jolt-verifier/src/stages/link/pointer/scalar.rs:45-55`,
`crates/binary-jolt-verifier/src/stages/link/pointer/scalar.rs:69-95`,
`crates/binary-jolt-verifier/src/stages/link/pointer/scalar.rs:109-142`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/reads.rs:104-107`). -/
def zicclsmCarryKeyedWeights
    (ν₀ : (s : OccupiedSlot adm.occupancy) → (zicclsmChunkKeys adm).Key s → (w : ℕ) →
      Fin (2 ^ 1) → Fin (2 ^ adm.occupancy.dim s.1) → Fin (2 ^ w) →
      Fin (2 ^ adm.layout.logT) → Fin (256 * 2 ^ view.logCommittedSheets) → F128)
    (s : OccupiedSlot adm.occupancy) (f : (zicclsmChunkKeys adm).Key s) (w : ℕ)
    (lane : Fin (2 ^ 1)) (g : Fin (2 ^ adm.occupancy.dim s.1)) (b : Fin (2 ^ w))
    (j : Fin (2 ^ adm.layout.logT)) (z : Fin (256 * 2 ^ view.logCommittedSheets)) : F128 :=
  match (f : ZicclsmPortField adm) with
  | carry i => straddleBaseReadWeights adm view (zicclsmSlotFamily s.1) g.val
      (carryTopRead (zicclsmBaseWidths adm) i.val) j z
  | _ => ν₀ s f w lane g b j z

variable {adm view}

/-- **The committed weights of the carry read of a base digit are its top-cell indicator**: only
the cell of block zero of digit `i` has a nonzero weight, and that weight is one. Admission gives
$\log K_{\mathrm{ram}} \ge 5$, so every base digit is at least one bit wide. -/
theorem straddleBaseReadWeights_carryTopRead (family : Family) (g : ℕ) {i : ℕ}
    (hi : i < (zicclsmBaseWidths adm).length) (j : Fin (2 ^ adm.layout.logT))
    (z : Fin (256 * 2 ^ view.logCommittedSheets)) :
    straddleBaseReadWeights adm view family g (carryTopRead (zicclsmBaseWidths adm) i) j z =
      if view.cellIndex (straddleRecordCell adm family g (.base i 0) 0 0) = some (j, z)
      then 1 else 0 := by
  have hk := straddleDigitWidths_pos (by have := adm.ramFive; omega) hi
  have hzero : ∀ d logBlock, logBlock < (zicclsmBaseWidths adm).getD d 0 →
      ¬(d = i ∧ logBlock = 0) → ∀ h ∈ Finset.range (2 ^ logBlock),
        (if view.cellIndex (straddleRecordCell adm family g (.base d logBlock) logBlock h) =
            some (j, z) then (carryTopRead (zicclsmBaseWidths adm) i).weight d
              (indicatorValue ((zicclsmBaseWidths adm).getD d 0) logBlock h) else 0) = 0 :=
    fun d logBlock hl hne h hh => by
      rw [carryTopRead_weight_eq_zero hl (Finset.mem_range.mp hh) hne, ite_self]
  rw [straddleBaseReadWeights, Finset.sum_eq_single_of_mem i (Finset.mem_range.mpr hi)
      fun d hd hdi => Finset.sum_eq_zero fun l hl =>
        Finset.sum_eq_zero (hzero d l (Finset.mem_range.mp hl) fun h => hdi h.1),
    Finset.sum_eq_single_of_mem 0 (Finset.mem_range.mpr hk)
      fun l hl hl0 => Finset.sum_eq_zero (hzero i l (Finset.mem_range.mp hl) fun h => hl0 h.2),
    pow_zero, Finset.sum_range_one, carryTopRead_weight_top hk]

/-- **Rust's carry reads are the top-cell indicators**: the chunk weights
`zicclsmCarryKeyedWeights` meet `ZicclsmCarryWeightsReadTopCells`, whatever the weights `ν₀` of
the other chunks. -/
theorem zicclsmCarryWeightsReadTopCells_keyed
    (ν₀ : (s : OccupiedSlot adm.occupancy) → (zicclsmChunkKeys adm).Key s → (w : ℕ) →
      Fin (2 ^ 1) → Fin (2 ^ adm.occupancy.dim s.1) → Fin (2 ^ w) →
      Fin (2 ^ adm.layout.logT) → Fin (256 * 2 ^ view.logCommittedSheets) → F128) :
    ZicclsmCarryWeightsReadTopCells adm view (zicclsmCarryKeyedWeights adm view ν₀) := by
  intro family h i g _ j z
  have hfam : zicclsmSlotFamily (adm.occupancy.familySlot family h).1 = family :=
    zicclsmSlotFamily_familySlotBit family
  have hi : i.val < (zicclsmBaseWidths adm).length := zicclsmBaseRest_add_one (adm := adm) ▸ i.2
  show straddleBaseReadWeights adm view _ g.val _ j z = _
  rw [hfam, straddleBaseReadWeights_carryTopRead family g.val hi]

/-- **The bounds carries hold at the Zicclsm port geometry with Rust's carry reads**: with the
chunk weights `zicclsmCarryKeyedWeights`, each family's carries are the one product over the base
digits, each reads no coordinate of a batch point, and its weights at a live record are the
indicator of its digit's committed top cell, with no premise. -/
theorem zicclsmBoundsCarryReads_keyed
    (ν₀ : (s : OccupiedSlot adm.occupancy) → (zicclsmChunkKeys adm).Key s → (w : ℕ) →
      Fin (2 ^ 1) → Fin (2 ^ adm.occupancy.dim s.1) → Fin (2 ^ w) →
      Fin (2 ^ adm.layout.logT) → Fin (256 * 2 ^ view.logCommittedSheets) → F128) :
    ZicclsmBoundsCarryReads adm view (zicclsmGeometry adm) (zicclsmChunkKeys adm)
      (zicclsmCarryKeyedWeights adm view ν₀) :=
  zicclsmBoundsCarryReads_of_topCells (zicclsmCarryWeightsReadTopCells_keyed ν₀)

end BinaryJoltQed.Piop.Stages
