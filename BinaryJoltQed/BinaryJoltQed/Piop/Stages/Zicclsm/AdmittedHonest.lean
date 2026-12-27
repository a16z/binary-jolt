import BinaryJoltQed.Piop.Stages.Zicclsm.Admitted
import BinaryJoltQed.Piop.Stages.Zicclsm.RowsHonest

/-!
# The honest straddle rows of the admitted instance

For the admitted Zicclsm instance, the honest writer fills the declared families' rectangles
with the live records of each family, the census's live count of them. When the placement is
valid and the committed data holds that arrangement, the decoded rows of the instance are the
live records followed by blank rows, and their digits are one-hot: the honest prover meets the
one-hot part of the input claims.

## Main definitions

* `ZicclsmAdmitted.Declared`, `ZicclsmAdmitted.liveCount`: the declared families and the live
  count of each family.

## Main results

* `ZicclsmAdmitted.straddleRowsOf_eq_honest`: the decoded rows are the honest rows.
* `ZicclsmAdmitted.straddleDigitsOneHot_of_honest`: the honest rows meet `StraddleDigitsOneHot`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive (OracleBundle)
open BinaryJoltQed.Piop.Straddle (Family Projected)

namespace ZicclsmAdmitted

variable (adm : ZicclsmAdmitted)

/-- **The families the instance declares**: those with a record dimension. -/
def Declared (family : Family) : Prop := (adm.occupancy.records family).isSome

/-- **The live count $L$ of each family**, from the public census. -/
def liveCount (family : Family) : ℕ := (adm.census family).live

variable {adm}

/-- A declared family has at most $R$ live records (`ZicclsmAdmitted.ranks_le`). -/
theorem liveCount_le_ranks {family : Family} (hd : adm.Declared family) :
    adm.liveCount family ≤ adm.ranks family := by
  obtain ⟨m, hm⟩ := Option.isSome_iff_exists.mp hd
  exact (adm.ranks_le family m hm).1

variable {O : OracleBundle} {view : TableView adm.layout O} {d : O.Data}
  {records : Family → ℕ → Projected}

/-- **The decoded rows of the instance are the honest rows**: with a valid placement, the
committed sheets of the placement, records the writer can encode and committed cells that hold
the honest arrangement, every rank of a declared family decodes to its live record, or to the
blank row from the live count up (`decodedRows_eq_honest`). -/
theorem straddleRowsOf_eq_honest
    (hv : adm.placement.Valid adm.ranks adm.layout.logT adm.layout.logKRam adm.Declared)
    (hsheets : view.logCommittedSheets = adm.placement.logCommittedSheets)
    (hfit : ∀ family, adm.Declared family → ∀ g < adm.liveCount family,
      StraddleRecordFits adm.layout.logT adm.layout.logKRam family (records family g))
    (hcells : StraddleCellsHonest adm.placement adm.ranks adm.layout.logKRam adm.Declared
      adm.liveCount records view d)
    {family : Family} (hd : adm.Declared family) (g : ℕ) :
    adm.straddleRowsOf view d family g = straddleHonestRows adm.liveCount records family g :=
  decodedRows_eq_honest hv hsheets (fun _ => liveCount_le_ranks) hfit hcells hd g

/-- **The honest rows meet the one-hot claim**: under the premises of
`straddleRowsOf_eq_honest` (records that fit are not needed), every digit of every live record
of a declared family sets at most one indicator. -/
theorem straddleDigitsOneHot_of_honest
    (hv : adm.placement.Valid adm.ranks adm.layout.logT adm.layout.logKRam adm.Declared)
    (hsheets : view.logCommittedSheets = adm.placement.logCommittedSheets)
    (hcells : StraddleCellsHonest adm.placement adm.ranks adm.layout.logKRam adm.Declared
      adm.liveCount records view d) :
    StraddleDigitsOneHot adm view d :=
  fun family m hm g _ => decodedOneHot_of_honest hv hsheets (fun _ => liveCount_le_ranks)
    hcells (by rw [Declared, hm, Option.isSome_some]) g

end ZicclsmAdmitted

end BinaryJoltQed.Piop.Stages
