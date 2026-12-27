import BinaryJoltQed.Piop.Stages.Zicclsm.BaseBound
import BinaryJoltQed.Piop.Stages.Zicclsm.Port.Route

/-!
# The open premises of the `RV64I_Zicclsm` certificate with no straddle family

Of the four straddle occupancies (no family, the load family only, the store family only, both),
the one with no family needs none of the port premises: there is no port member and no declared
family, so the claim that the port products sum to the true port values
(`ZicclsmPortSumsHold`), the claims of the port members that read no port value
(`ZicclsmRouterPortClaims`) and the claim that the bounds member reads the top indicators of the
base digits (`StraddleBoundsRead`) hold for every port table and committed data. Rust gives a
straddle slot only to a declared straddle family
(`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs:91-92`).

## Main statements

* `isEmpty_member_of_any_eq_false`: with no family there is no port member.
* `zicclsmPortSumsHold_of_any_eq_false`, `zicclsmRouterPortClaims_of_any_eq_false`,
  `straddleBoundsRead_of_any_eq_false`: the three premises hold with no family.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive
open BinaryJoltQed.Verifier (Admitted)
open BinaryJoltQed.Verifier.Transcript (F128)
open StraddlePort

namespace StraddlePort

variable {occ : ZicclsmOccupancy}

/-- **With no declared family there is no port member**: every member sits in a declared slot. -/
theorem isEmpty_member_of_any_eq_false (h : occ.any = false) : IsEmpty (Member occ) := by
  obtain rfl := (ZicclsmOccupancy.any_eq_false_iff occ).mp h
  exact ⟨fun ⟨⟨s, _⟩, hs, _⟩ => by cases s <;> exact Bool.false_ne_true hs⟩

end StraddlePort

section Empty

variable {O : OracleBundle} {admitted : Admitted} {occ : ZicclsmOccupancy} {counts : DrawCounts}
  {PortIn : Type} {H : PortMemoryHooks O admitted.logKRam admitted.logT}
  (plan : ZicclsmPortPlan occ H)
  (pubOf : PortIn → ZicclsmPortPoints admitted → (s : OccupiedSlot occ) →
    Publics (occ.dim s.1) (counts.cycle s.1) (counts.base s.1))
  (G : Geometry occ counts)
  (table : ZicclsmPortPoints admitted → (s : OccupiedSlot occ) → G.Field s → O.Data →
    Fin (2 ^ 1) → Fin (2 ^ occ.dim s.1) → F128)

/-- **With no declared family the port products sum to the true port values**: there is no
`PortAccess` or `PortWrite` member to check. -/
theorem zicclsmPortSumsHold_of_any_eq_false (h : occ.any = false) :
    ZicclsmPortSumsHold plan pubOf G table :=
  fun _ _ _ m => (isEmpty_member_of_any_eq_false h).elim m

/-- **With no declared family the port members that read no port value hold**: there is no
port member. -/
theorem zicclsmRouterPortClaims_of_any_eq_false (h : occ.any = false) (p : PortIn)
    (q : ZicclsmPortPoints admitted) (d : O.Data) :
    ZicclsmRouterPortClaims pubOf G table p q d :=
  fun m => (isEmpty_member_of_any_eq_false h).elim m

end Empty

/-- **With no declared family the bounds member reads the top indicators**: the claim is about
the live records of the declared families, and there are none. -/
theorem straddleBoundsRead_of_any_eq_false (adm : ZicclsmAdmitted) {O : OracleBundle}
    {counts : DrawCounts} (G : Geometry adm.occupancy counts)
    (pub : (s : OccupiedSlot adm.occupancy) →
      Publics (adm.occupancy.dim s.1) (counts.cycle s.1) (counts.base s.1))
    (table : (s : OccupiedSlot adm.occupancy) → G.Field s → O.Data →
      Fin (2 ^ 1) → Fin (2 ^ adm.occupancy.dim s.1) → F128)
    (view : TableView adm.layout O) (d : O.Data) (h : adm.occupancy.any = false) :
    StraddleBoundsRead adm G pub table view d := by
  intro family hs
  obtain ⟨hl, hst⟩ := adm.records_eq_none_of_any_eq_false h
  cases family
  · rw [ZicclsmOccupancy.records_load, hl] at hs
    exact (Bool.false_ne_true hs).elim
  · rw [ZicclsmOccupancy.records_store, hst] at hs
    exact (Bool.false_ne_true hs).elim

end BinaryJoltQed.Piop.Stages
