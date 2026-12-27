import BinaryJoltQed.Piop.Composition.Proofs.Honest.Comparison
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Port.Rows
import BinaryJoltQed.Piop.Composition.Proofs.Honest.ReadInput
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Segments
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Writes

/-!
# Honest port tables and memory reads

Store slots follow the writer's order. The memory scan sums the same records in the
decoder's order, ignoring the unused source of each load.
-/

namespace BinaryJoltQed.Piop.Composition

open Interactive Verifier.Transcript Spec Memory Reduce.Ports
open private family_geometry from BinaryJoltQed.Piop.Composition.Proofs.Honest.Segments

variable {bundle : OracleBundle} {admitted : Verifier.Admitted}
  {view : Reduce.Cycles.TableView admitted bundle} {geometry : PortGeometry}
  {native : Bytecode.NativeConfiguration admitted}
  {shape : Shape} {inst : Instance shape} {sheets : Witness shape}

/-- Discarding a load's source leaves the filtered store list unchanged. -/
private theorem committed_stores (records : List Rv64i.StraddleRecord) :
    ((records.map Rv64i.StraddleRecord.committed).filter fun r => r.kind.isStore) =
      records.filter fun r => r.kind.isStore := by
  induction records with
  | nil => rfl
  | cons r rest ih =>
    cases h : r.kind.isStore <;> simp [Rv64i.StraddleRecord.committed, h, ih]

/-- When the store family is absent, its header reserves no slots. -/
private theorem absent_stores (selected : geometry = PortGeometry.ofAdmitted inst.admitted)
    (absent : geometry.occupied .store = false) : inst.header.familySlots .store = 0 := by
  subst geometry
  unfold PortGeometry.ofAdmitted at absent
  rw [(acceptedFields inst).1] at absent
  change (inst.header.familySlots .store != 0) = false at absent
  simpa using absent

/-- Every occupied family lists exactly the corresponding records, up to zero padding. -/
def PortCensus (tables : PortTables geometry) (records : List Rv64i.StraddleRecord) : Prop :=
  ∃ original : List Rv64i.StraddleRecord, records.Perm (original.map Rv64i.StraddleRecord.committed) ∧
    ∀ family ∈ occupiedFamilies geometry,
      let entries := original.filter fun r => Spec.headerFamily r.family = family.headerFamily
      entries.length ≤ 2 ^ geometry.recordBits family ∧
        TableDecodes (pointerReads geometry family) (tables family)
          (fun slot => entries[vertexIndex slot]?)

/-- The memory table takes its first 256 columns from the original witness. -/
theorem native_sheet (placement : PortPlacement geometry view) (rows : NativeRows inst native)
    (data : bundle.Data) (trace : BitTable admitted)
    (same : HEq trace (sheets ⟨0, Nat.two_pow_pos _⟩))
    (size : view.logTraceSheets = 0)
    (reads : ∀ j z, view.cells data j z = if cell (shape := shape) sheets j.val z.val then 1 else 0) :
    (valueTables native placement).trace data = fieldTable trace := by
  have time := rows.1
  have table : trace = fun cycle =>
      sheets ⟨0, Nat.two_pow_pos _⟩ (Fin.cast (congrArg (2 ^ ·) time) cycle) :=
    eq_of_heq (same.trans (original_trace time sheets).symm)
  have width : view.traceColumns = 256 := by simp [Reduce.Cycles.SizedTable.traceColumns, size]
  funext j y
  change Fin (2 ^ admitted.logT) at j
  have within : y.val < view.traceColumns := by rw [width]; exact y.isLt
  change Reduce.Cycles.sheetZero (view.traceRow data j) y = _
  rw [Reduce.Cycles.sheetZero, dite_eq_left within]
  change view.cells data j (view.traceColumn ⟨y.val, within⟩) = _
  erw [reads j (view.traceColumn ⟨y.val, within⟩)]
  have sheet : Fin.ofNat (2 ^ shape.placement.logSheets) (y.val / 256) =
      ⟨0, Nat.two_pow_pos _⟩ := Fin.ext (by simp [Nat.div_eq_of_lt y.isLt])
  have cycle : Fin.ofNat (2 ^ shape.logT) j.val = Fin.cast (congrArg (2 ^ ·) time) j :=
    Fin.ext (Nat.mod_eq_of_lt (by rw [← time]; exact j.isLt))
  have column : Fin.ofNat 256 y.val = y := Fin.ext (Nat.mod_eq_of_lt y.isLt)
  change (if cell (shape := shape) sheets j.val y.val then 1 else 0) = _
  rw [cell, sheet, cycle, column, table]
  rfl

end BinaryJoltQed.Piop.Composition
