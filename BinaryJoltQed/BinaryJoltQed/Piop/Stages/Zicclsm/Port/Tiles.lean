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
* `portTilesLive_portPublics`: the same for the tail's port publics, which add the port values.
* `ZicclsmAdmitted.straddleTablesValid_of_censusTiles`: the decoded tables are in range with the
  census tiles, from the one-hot digits, the port claims and the bounds carries.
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

theorem zicclsmSlotFamily_familySlotBit (family : Family) :
    zicclsmSlotFamily (familySlotBit family) = family := by
  cases family <;> rfl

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

theorem zicclsmFixedPublics_tile
    (tile : (s : OccupiedSlot adm.occupancy) → Fin (2 ^ adm.occupancy.dim s.1) → F128)
    (r : PortIn) (q : ZicclsmPortPoints admitted) (s : OccupiedSlot adm.occupancy) :
    (zicclsmFixedPublics base tile pushW r q s).tile = tile s :=
  rfl

/-- **Public data with the census tiles carry the family tiles**, at every router data and port
points. -/
theorem portTilesLive_fixedPublics (r : PortIn) (q : ZicclsmPortPoints admitted) :
    PortTilesLive adm (zicclsmFixedPublics base (zicclsmCensusTile adm) pushW r q) :=
  fun family h => (zicclsmFixedPublics_tile adm base pushW (zicclsmCensusTile adm) r q
    (adm.occupancy.familySlot family h)).trans
    (congrArg (fun f => liveTile (adm.census f).live) (zicclsmSlotFamily_familySlotBit family))

variable {O : OracleBundle} {H : PortMemoryHooks O admitted.logKRam admitted.logT}
  (plan : ZicclsmPortPlan adm.occupancy H)

theorem zicclsmPortPublics_tile
    (pubOf : PortIn → ZicclsmPortPoints admitted → (s : OccupiedSlot adm.occupancy) →
      Publics (adm.occupancy.dim s.1) (counts.cycle s.1) (counts.base s.1))
    (x : ZicclsmPortInput PortIn admitted H adm.occupancy.hasStore)
    (s : OccupiedSlot adm.occupancy) :
    (zicclsmPortPublics plan pubOf x s).tile = (pubOf x.router x.points s).tile :=
  rfl

/-- **The tail's port publics with the census tiles carry the family tiles**: the port values
that the tail adds to the public data (`zicclsmPortPublics`) leave the tiles alone
(`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs:67-108`). -/
theorem portTilesLive_portPublics
    (x : ZicclsmPortInput PortIn admitted H adm.occupancy.hasStore) :
    PortTilesLive adm (zicclsmPortPublics plan
      (zicclsmFixedPublics base (zicclsmCensusTile adm) pushW) x) :=
  fun family h => (zicclsmPortPublics_tile adm plan _ x _).trans
    (portTilesLive_fixedPublics adm base pushW x.router x.points family h)

/-- **The decoded tables are in range with the census tiles**: for the tail's port publics with
the tiles that the verifier computes from the census, the one-hot digits, the port claims of
`memory.bytecode` at the port input `x` when a family is declared (`PortGapsVanish`, tables at
the points of `x`) and the bounds carries reading the top cells (`BoundsCarriesReadTopCells`)
give `StraddleTablesValid` on the decoded rows. The tile premise of
`ZicclsmAdmitted.straddleTablesValid_of_zicclsm` holds by `portTilesLive_portPublics`. -/
theorem ZicclsmAdmitted.straddleTablesValid_of_censusTiles {G : Geometry adm.occupancy counts}
    {view : TableView adm.layout O} {d : O.Data}
    {x : ZicclsmPortInput PortIn admitted H adm.occupancy.hasStore}
    {table : ZicclsmPortPoints admitted → (s : OccupiedSlot adm.occupancy) → G.Field s →
      O.Data → Fin (2 ^ 1) → Fin (2 ^ adm.occupancy.dim s.1) → F128}
    (hone : StraddleDigitsOneHot adm view d)
    (hgap : adm.occupancy.any = true → PortGapsVanish adm G ZicclsmPortInput.points
      (zicclsmPortPublics plan (zicclsmFixedPublics base (zicclsmCensusTile adm) pushW))
      (Geometry.DrawnTables.ofTable G table) x d)
    (hcarry : BoundsCarriesReadTopCells adm G (table x.points) view d) :
    StraddleTablesValid adm (adm.straddleRowsOf view d) :=
  ZicclsmAdmitted.straddleTablesValid_of_zicclsm hone hgap
    (portTilesLive_portPublics adm base pushW plan x) hcarry

end BinaryJoltQed.Piop.Stages
