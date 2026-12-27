import BinaryJoltQed.Piop.Stages.Zicclsm.BaseBound
import BinaryJoltQed.Piop.Stages.Zicclsm.Port.Hooks

/-!
# The census tiles of the port publics

The verifier computes the tile of each declared family from the census: record `g` is selected
exactly when `g < L`, for the family's live count `L`
(`crates/binary-jolt-verifier/src/stages/reduce/ports/family.rs::TileTable::selects`, lines
172-175). Public data whose tiles are built that way satisfy `PortTilesLive` by definition.

## Main definitions

* `zicclsmSlotFamily`: the family of a straddle slot.
* `zicclsmCensusTile`: the tile of a slot from the census.

## Main statements

* `portTilesLive_fixedPublics`: `PortTilesLive` for fixed public data with the census tiles.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive (OracleBundle)
open BinaryJoltQed.Piop.Straddle (Family)
open BinaryJoltQed.Verifier (Admitted)
open BinaryJoltQed.Verifier.Transcript (F128)
open StraddlePort

/-- The family of a straddle slot, the inverse of `familySlotBit`: slot `false` is the load
family and slot `true` the store family
(`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs:92`). -/
def zicclsmSlotFamily : Bool → Family
  | false => .load
  | true => .store

variable (adm : ZicclsmAdmitted)

/-- **The tile of slot `s` from the census**: the indicator of the live records of the slot's
family. -/
def zicclsmCensusTile (s : OccupiedSlot adm.occupancy) : Fin (2 ^ adm.occupancy.dim s.1) → F128 :=
  liveTile (adm.census (zicclsmSlotFamily s.1)).live

variable {admitted : Admitted} {counts : DrawCounts} {PortIn : Type}
  (base : PortIn → (s : OccupiedSlot adm.occupancy) →
    Publics (adm.occupancy.dim s.1) (counts.cycle s.1) (counts.base s.1))
  (pushW : (s : OccupiedSlot adm.occupancy) → Fin (2 ^ 1) →
    Fin (2 ^ adm.occupancy.dim s.1) → Fin (2 ^ admitted.logKRam) → F128)

/-- **Public data with the census tiles carry the family tiles**, at every router data and port
points. -/
theorem portTilesLive_fixedPublics (r : PortIn) (q : ZicclsmPortPoints admitted) :
    PortTilesLive adm (zicclsmFixedPublics base (zicclsmCensusTile adm) pushW r q) := by
  intro family _
  cases family <;> rfl

end BinaryJoltQed.Piop.Stages
