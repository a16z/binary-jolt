import BinaryJoltQed.Piop.Stages.M.Bridge.Cycles.Cells

/-!
# No straddle slot without Zicclsm

The cell links of the RV64IM bridge (`M.bridgeCell_eq_router_of_decoded`) take two premises: the
bridge's straddle records are the ones that the machine decodes, and the header declares no slot
for either straddle family. This file proves the second from admission. Rust's
`check_capacities` counts the entries that the registration's record domains name and rejects the
header unless every entry is counted
(`crates/binary-jolt-verifier/src/admission/descriptor/capacity.rs:76-94`). A registration
without Zicclsm has no straddle domain (`record_type`, lines 22-35, names a straddle type only
from the Zicclsm slot), so an admitted header has no straddle entry, and each straddle family has
zero slots.

## Main statements

* `Spec.Header.familySlots_eq_zero`: an admitted header of a registration without Zicclsm
  declares no straddle slot.
* `Spec.Instance.admitted_header`: the admitted header of an instance is its header.
* `M.noStraddleRecords_of_rv64im`: a decoded bridge view of an instance without Zicclsm decodes
  no straddle record.
* `M.bridgeCell_eq_router_of_rv64im`, `M.bridgeGatherWords_eq_router_of_rv64im`: the cell links
  of the bridge with only the decoding premise and the configuration.
-/

noncomputable section

namespace BinaryJoltQed.Spec

/-- The record types of a registration are distinct. -/
theorem Registration.recordTypes_nodup (registration : Registration) :
    registration.recordTypes.Nodup := by
  unfold Registration.recordTypes
  cases registration.configuration.zicclsm <;> cases registration.configuration.m <;> decide

/-- **An admitted header of a registration without Zicclsm declares no straddle slot.** Admission
counts the present types among the registration's record types and requires the count to be the
number of entries; without Zicclsm no straddle type is among them, so a straddle entry would be
an entry that no domain counts.
`crates/binary-jolt-verifier/src/admission/descriptor/capacity.rs:76-94` (`check_capacities`) -/
theorem Header.familySlots_eq_zero {registration : Registration} {logT : ℕ}
    {header : Header registration.configuration logT}
    (valid : recordsAdmitted registration logT header.records = true)
    (noZicclsm : registration.configuration.zicclsm = false) (family : StraddleFamily) :
    header.familySlots family = 0 := by
  let rs := header.records
  let ty := family.recordType
  let seen := registration.recordTypes.filter fun type => (rs.get type).isSome
  let keys := rs.map Full.RecordEntry.type
  have keyOf (type) (present : (rs.get type).isSome) : type ∈ keys.toFinset := by
    obtain ⟨e, he⟩ := Option.isSome_iff_exists.mp present
    have hit := List.find?_some (p := fun a : Full.RecordEntry => a.type == type) he
    exact List.mem_toFinset.mpr (List.mem_map.mpr
      ⟨e, List.mem_of_find?_eq_some he, eq_of_beq hit⟩)
  have subset : seen.toFinset ⊆ keys.toFinset :=
    fun type h => keyOf type (List.mem_filter.mp (List.mem_toFinset.mp h)).2
  simp only [recordsAdmitted, Bool.and_eq_true, beq_iff_eq] at valid
  have length : seen.length = rs.length := valid.1.2
  have same : seen.toFinset = keys.toFinset := by
    apply Finset.eq_of_subset_of_card_le subset
    rw [List.toFinset_card_of_nodup (registration.recordTypes_nodup.filter _), length]
    exact (List.toFinset_card_le _).trans_eq (List.length_map ..)
  change rs.capacityOf ty = 0
  cases hget : rs.get ty with
  | none => simp only [Full.RecordEntries.capacityOf, hget, Option.map_none, Option.getD_none]
  | some e =>
    have mem : ty ∈ seen.toFinset := same ▸ keyOf ty (by simp only [hget, Option.isSome_some])
    have covered := (List.mem_filter.mp (List.mem_toFinset.mp mem)).1
    have notM (c : Fin Verifier.mClassCount) : Full.RecordType.m c ≠ family.recordType := by
      intro h
      cases family <;> cases h
    simp only [Registration.recordTypes, noZicclsm, Bool.false_eq_true, ↓reduceIte,
      List.nil_append] at covered
    cases m : registration.configuration.m
    · simp only [m, Bool.false_eq_true, ↓reduceIte, List.not_mem_nil] at covered
    · simp only [m, ↓reduceIte] at covered
      obtain ⟨c, -, h⟩ := List.mem_map.mp covered
      exact (notM c h).elim

/-- **The admitted header of an instance is its header**: header admission returns the header
it checked.
`crates/binary-jolt-verifier/src/statement/registration.rs::validate_registration_header` -/
theorem Instance.admitted_header {shape : Shape} (inst : Instance shape) :
    inst.admitted.header = inst.header := by
  have accepted := inst.accepted
  generalize inst.admitted = admitted at accepted ⊢
  unfold admitHeader at accepted
  have valid := admitted.validRegistration
  simp only [valid.1, valid.2.1, valid, ↓reduceIte, ↓reduceDIte] at accepted
  cases checked : admitBase inst.statement shape.logT (shape.header inst.finalPc).logKRam.toNat
      (shape.header inst.finalPc).finalPc <;>
    simp only [checked, Except.mapError, bind, Except.bind, pure, Except.pure,
      throw, throwThe, MonadExceptOf.throw] at accepted <;>
    repeat' first | contradiction | split at accepted
  cases accepted
  rfl

/-- **An instance without Zicclsm declares no straddle slot**: its header passed admission
(`Admitted.recordsValid`), and admission without Zicclsm leaves no straddle entry. -/
theorem Instance.familySlots_eq_zero {shape : Shape} (inst : Instance shape)
    (noZicclsm : shape.configuration.zicclsm = false) (family : StraddleFamily) :
    inst.header.familySlots family = 0 := by
  rw [← inst.admitted_header]
  exact Header.familySlots_eq_zero inst.admitted.recordsValid noZicclsm family

end BinaryJoltQed.Spec

namespace BinaryJoltQed.Piop.Stages

open Interactive (OracleBundle)
open BinaryJoltQed.Protocol.EvalContext (mleAt slice)
open BinaryJoltQed.Verifier.Transcript (F128)

namespace M

open Integer.Bridge (BridgeView CoverageOutput)

variable {O : OracleBundle} (view : BridgeView O) {shape : Spec.Shape}
  (inst : Spec.Instance shape) (read : O.Data → Spec.Instance.Sheets shape)

/-- **A bridge view decoded by an instance without Zicclsm decodes no straddle record**: the
header of an admitted instance without Zicclsm declares no straddle slot
(`Spec.Instance.familySlots_eq_zero`), so the decoder returns no record. On RV64IM the configured
plan builds the view with `inst.decodeStraddle ∘ read`, so `decoded` holds by `rfl` there. -/
theorem noStraddleRecords_of_rv64im (decoded : view.straddles = inst.decodeStraddle ∘ read)
    (noZicclsm : shape.configuration.zicclsm = false) (d : O.Data) :
    NoStraddleRecords view d :=
  noStraddleRecords_of_decoded view inst read decoded (inst.familySlots_eq_zero noZicclsm) d

/-- **The gather's native cells are the router cells at $r_3$** for a bridge view decoded by an
admitted instance without Zicclsm. -/
theorem bridgeCell_eq_router_of_rv64im
    (decoded : view.straddles = inst.decodeStraddle ∘ read)
    (noZicclsm : shape.configuration.zicclsm = false)
    (y : RouterCyclesInput (CoverageOutput view.logRecords view.sourceCount
      view.registration.endpointCount) view.sourceCount) (d : O.Data) (x : Fin 17 → F128)
    (hx : y.pending.bitPoint = slice x 0 6) (r : Fin view.logT → F128) (e : BridgeGatherCell) :
    mleAt r (cycleTable view.logT ((bridgeCycleSources view).cell y d e)) =
      (bridgeCycleRouters view).honest d x r e.routerCell :=
  bridgeCell_eq_router view y d x hx
    (noStraddleRecords_of_rv64im view inst read decoded noZicclsm d) r e

/-- **The cells of the gather's terminal are the router cells** for a bridge view decoded by an
admitted instance without Zicclsm. -/
theorem bridgeGatherWords_eq_router_of_rv64im
    (decoded : view.straddles = inst.decodeStraddle ∘ read)
    (noZicclsm : shape.configuration.zicclsm = false)
    (y : SlotsPrefixOutput view.logT (CoverageOutput view.logRecords view.sourceCount
      view.registration.endpointCount) Unit) (d : O.Data) (r : Fin view.logT → F128) :
    ((bridgeCycleSources view).gather.honestWords
        (y.rv64imCyclesInput (n := view.sourceCount)).2 r d).1 =
      fun e => (bridgeCycleRouters view).honest d y.x r e.routerCell :=
  bridgeGatherWords_eq_router view y d
    (noStraddleRecords_of_rv64im view inst read decoded noZicclsm d) r

end M

end BinaryJoltQed.Piop.Stages
