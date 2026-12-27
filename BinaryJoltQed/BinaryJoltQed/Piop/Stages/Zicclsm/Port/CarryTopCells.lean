import BinaryJoltQed.Piop.Stages.Zicclsm.Port.CarryKeys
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

## Main definitions

* `ZicclsmCarryWeightsReadTopCells`: the weights of each carry are the indicator of the committed
  top cell of its digit.

## Main statements

* `zicclsmBoundsCarryReads_of_topCells`: these weights give `ZicclsmBoundsCarryReads` for the
  Zicclsm port geometry and its committed chunks.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive (OracleBundle)
open BinaryJoltQed.Protocol
open BinaryJoltQed.Verifier.Transcript (F128)
open StraddlePort ZicclsmField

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

end BinaryJoltQed.Piop.Stages
