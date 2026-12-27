import BinaryJoltQed.Piop.Stages.Cert.Output
import BinaryJoltQed.Piop.Stages.Zicclsm.Sail.OneHotDigits

/-!
# The base words of the straddle records from the port members

The Sail reconstruction needs, for every live record of a declared family, that the successor
$A + 1$ of its base word is a RAM word: a straddling access touches words $A$ and $A + 1$. The
front chain of the `RV64I_Zicclsm` verifier does not check this. The tail does, with the port
member `PortBounds`, whose target is zero
(`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs:216-282`): at a live record
its gap is the product, over the base digits, of the top indicators of the digit values, so some
digit is below its top value and $A + 1 \le K - 1$.

The tail's input claims state the gaps of the port members that read no port value at every
port point (`ZicclsmRouterPortClaims`), and `PortBounds` is one of them. This file reads the
bound from those claims. The step from the gap to the bound needs the base digits one-hot
(`StraddleBaseDigitsOneHot`, which the `PortOneHot` claims at every port point give,
`ZicclsmBaseOneHotRead`) and the bounds carries reading the committed top cells
(`BoundsCarriesReadTopCells`).

## Main statements

* `ZicclsmAdmitted.straddleBase_succ_lt_of_routerGaps`: one-hot base digits, the gaps of the port
  members other than `PortAccess` and `PortWrite`, and the bounds read give $A + 1 < K$ for
  every live record.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive (OracleBundle)
open BinaryJoltQed.Piop.Straddle (Family)
open BinaryJoltQed.Verifier.Transcript (F128)
open StraddlePort

variable {adm : ZicclsmAdmitted} {O : OracleBundle} {counts : DrawCounts}
  {G : Geometry adm.occupancy counts}

/-- **`PortBounds` keeps the base word off the last RAM word**, from the gaps of the port members
that read no port value: with one-hot base digits, the gap of every member other than `PortAccess`
and `PortWrite` zero (the form in which the tail's input claims state them) and the bounds member
reading the decoded top indicators, every live record of a declared family has $A + 1 < K$. As
`ZicclsmAdmitted.straddleBase_succ_lt`, which asks for the gap of every member; only the
`PortBounds` gap is read.
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs:216-282` -/
theorem ZicclsmAdmitted.straddleBase_succ_lt_of_routerGaps {view : TableView adm.layout O}
    {d : O.Data}
    {pub : (s : OccupiedSlot adm.occupancy) →
      Publics (adm.occupancy.dim s.1) (counts.cycle s.1) (counts.base s.1)}
    {table : (s : OccupiedSlot adm.occupancy) → G.Field s → O.Data →
      Fin (2 ^ 1) → Fin (2 ^ adm.occupancy.dim s.1) → F128}
    (hone : StraddleBaseDigitsOneHot adm view d)
    (hgap : ∀ m : Member adm.occupancy, m.1.2 ≠ .portAccess → m.1.2 ≠ .portWrite →
      (G.products m).gap (pub m.slot) (fun f => table m.slot f d) (tauIdx m.slot) = 0)
    (hread : StraddleBoundsRead adm G pub table view d)
    (family : Family) (m : ℕ) (hm : adm.occupancy.records family = some m)
    (g : ℕ) (hg : g < (adm.census family).live) :
    (adm.straddleRowsOf view d family g).baseWord + 1 < 2 ^ adm.layout.logKRam := by
  have hs : (adm.occupancy.records family).isSome = true := by rw [hm]; rfl
  have hlt : g < 2 ^ adm.occupancy.dim (adm.occupancy.familySlot family hs).1 := by
    rw [adm.occupancy.dim_familySlot hm]
    exact hg.trans_le ((adm.ranks_le family m hm).1.trans (adm.ranks_le family m hm).2)
  obtain ⟨htile, k, f, hc, hk, htab⟩ := hread family hs ⟨g, hlt⟩ hg
  have hz := bounds_eq_zero_of_gap (adm.occupancy.familySlot family hs) (G.shape _) (pub _)
    (fun f => table _ f d)
    (hgap ⟨(familySlotBit family, .portBounds), (adm.occupancy.familySlot family hs).2, rfl⟩
      nofun nofun)
    ⟨g, hlt⟩
  simp only [hc, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero, htile,
    one_mul, List.prod_ofFn, htab] at hz
  obtain ⟨i, -, hi0⟩ := Finset.prod_eq_zero_iff.mp hz
  have hi : straddleRecordBit adm.placement adm.ranks adm.layout.logKRam view d family g
      (.base i.val 0) 0 0 = false :=
    view.cellSet_eq_false_of_cellValue_eq_zero d hi0
  have hj : i.val < (straddleDigitWidths adm.layout.logKRam).length := hk ▸ i.isLt
  have := straddlePointer_add_two_le _ _ (hone family m hm g hg) hj
    (straddleDigitWidths_getD_pos hj) hi
  rw [straddleDigitWidths_sum] at this
  exact Nat.lt_of_succ_le this

end BinaryJoltQed.Piop.Stages
