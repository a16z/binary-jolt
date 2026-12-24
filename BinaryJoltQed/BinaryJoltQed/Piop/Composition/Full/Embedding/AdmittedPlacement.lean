import BinaryJoltQed.Piop.Composition.Full.Embedding.Projection
import BinaryJoltQed.Piop.Composition.Full.Program.Proofs.RowsEncoded
import BinaryJoltQed.Spec.Full.Epoch1.BaseGeometry

/-!
# What full admission gives of `Instance.Projects`

`Instance.Projects` lists what a full statement at a plain shape needs for an epoch-1 instance.
This file derives its placement, budget and codec fields from header admission and the public
program.

* `nativeSheets`, `digits`, `committed`: the compiled geometry check, since the projected
  placement keeps the native chunk counts and the committed sheets.
* `tiles`, `coefficients`, `reads`: in scope the resources of the full placement are today's
  counts at the projected placement. The tiles also count the Xbigint rectangles, so the full
  check bounds today's tiles.
* `encoded`, `sourceRows`: the public source lowers to the public rows, and every row that
  `fullSet` lowers to passes the codec checks. Under a base configuration every listed instruction
  is an RV64IM instruction with an even offset.
* `placement`: the full check does not imply today's check, because the placement mirror is
  abstract. `TodayPlacementLaw` is the unproved premise.

## Main results

* `boundOf_inScope`: in scope the resources of a placement are those of its projection.
* `Instance.rowsEncoded`: the public rows satisfy the codec identities.
* `Instance.configuredSourceRows`: every valid row is a configured source row.
* `Instance.projects_of_headerAdmitted`: header admission, the layout fields and
  `TodayPlacementLaw` give `Instance.Projects`.
-/

noncomputable section

namespace BinaryJoltQed.Spec.Full.Epoch1

open Bytecode Verifier Rv64i
open BinaryJoltQed.Full (InstructionSet fullSet baseProgram BaseConfiguration)
open BinaryJoltQed.Run (rowIndex_pc pc_of_rowIndex evenOffset_of_sourceDecodes)
open BinaryJoltQed.Piop.Composition.Full.Program (LowersTo fullSet_lowersCodecRows kinds_registers
  target_window)

variable {core : Spec.Epoch1.Shape} {placement : _root_.BinaryJoltQed.Full.Placement}
  {plan : Option _root_.BinaryJoltQed.Full.JointPlan}
  {oracle : CommittedOracle (fullSet core.configuration)}

/-! ### The native and resource budgets -/

/-- The projected placement has the native sheet count of the full placement: both read the
same chunk counts. -/
theorem basePlacement_nativeLogSheets (placement : _root_.BinaryJoltQed.Full.Placement)
    (logKBytecode logKRam : ℕ) :
    (basePlacement placement).nativeLogSheets logKBytecode logKRam =
      placement.native.logSheets logKBytecode logKRam := by
  simp [Full.NativeLayout.logSheets, Spec.Placement.nativeLogSheets, Full.clog2_eq_clog,
    Full.NativeLayout.usedColumns, Full.NativeLayout.widths, Spec.Placement.widths, basePlacement,
    Protocol.Layout.width]

/-- **The clauses of the compiled geometry check.** The native sheets and digits fit the native
policy, the committed row exponent is registered, and the resources exist and fit the caps.
`crates/binary-jolt-verifier/src/admission/descriptor/domain.rs:390`
(`RegistrationDescriptor::check_compiled_geometry`) -/
theorem geometryAdmitted_parts {r : Full.Epoch1.Registration} {logT logKRam logKBytecode : ℕ}
    {entries : Full.Epoch1.RecordEntries} {placement : _root_.BinaryJoltQed.Full.Placement}
    (geometry : geometryAdmitted r logT logKRam logKBytecode entries placement = true) :
    2 ^ placement.native.logSheets logKBytecode logKRam ≤ r.nativePolicy.nativeSheetsMax ∧
      (∀ xs ∈ [(placement.widths logKBytecode logKRam).bytecode,
          (placement.widths logKBytecode logKRam).ram],
        xs.length ≤ r.nativePolicy.digitCountMax ∧ ∀ w ∈ xs, w ≤ r.nativePolicy.digitWidthMax) ∧
      Full.maskContains r.sizes.committedRowBits (placement.logRows logT) = true ∧
      ∃ bound, Full.Epoch1.boundOf placement r.configuration logT logKRam logKBytecode entries =
          some bound ∧ bound.tiles ≤ r.caps.tiles ∧
        bound.coefficientEntries ≤ r.caps.expandedCoefficients ∧
        bound.pointerReadEntries ≤ r.caps.pointerReadEntries := by
  unfold geometryAdmitted at geometry
  cases hb : Full.Epoch1.boundOf placement r.configuration logT logKRam logKBytecode entries with
  | none => simp [hb] at geometry
  | some bound =>
    simp only [hb, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at geometry
    obtain ⟨⟨⟨sheets, digits⟩, committed⟩, ⟨⟨⟨-, tiles⟩, coefficients⟩, reads⟩⟩ := geometry
    exact ⟨sheets, fun xs mem => by simpa [List.all_eq_true] using digits xs mem, committed,
      bound, rfl, tiles, coefficients, reads⟩

/-- A balanced pointer of `count` digits has `count` digits, so its widths are the balanced
widths of its own length. -/
theorem balancedWidths_length {logT count : ℕ} {widths : List ℕ}
    (balanced : Full.balancedPointer logT count = some widths) :
    Protocol.Layout.balancedWidths logT widths.length = widths := by
  unfold Full.balancedPointer at balanced
  dsimp only at balanced
  split at balanced
  · obtain rfl := Option.some.inj balanced
    have length : (Protocol.Layout.balancedWidths logT count).length = count := by
      simp [Protocol.Layout.balancedWidths]
    rw [length]
  · cases balanced

/-- **In scope the resources of a placement are those of its projection.** The tiles count the
retained, Xbigint and M rectangles. With no Zbc, Xgf128 or Keccak family the only pointer charge
is the M pointer's, whose digits are the balanced widths of the projected pointer chunk count. So
the expanded coefficients and pointer reads are today's counts at the projected placement.
`crates/binary-jolt-verifier/src/admission/bounds.rs:147` (`CompilationBound::staged`) -/
theorem boundOf_inScope {cfg : Configuration} {logT logKRam logKBytecode : ℕ}
    {entries : Full.Epoch1.RecordEntries} {placement : _root_.BinaryJoltQed.Full.Placement}
    {bound : Full.CompilationBound} (scope : cfg.InScope = true)
    (enabled : entries.enabled cfg = true)
    (pointer : placement.integerPointer.isSome = placement.integer.isSome)
    (balanced : ∀ widths ∈ placement.integerPointer,
      ∃ count, Full.balancedPointer logT count = some widths)
    (bounded : Full.Epoch1.boundOf placement cfg logT logKRam logKBytecode entries = some bound) :
    bound.tiles = placement.allRects.length ∧
      bound.coefficientEntries =
        (basePlacement placement).expandedCoefficients logT logKBytecode logKRam ∧
      bound.pointerReadEntries = (basePlacement placement).pointerReadEntries logT := by
  unfold Full.Epoch1.boundOf Full.Epoch1.chargesOf at bounded
  rw [keccakPartitions_eq_nil scope enabled, binaryFamilies_eq_nil scope enabled] at bounded
  cases hP : placement.integerPointer with
  | none =>
    have hI : placement.integer = none := by
      rw [hP] at pointer
      exact Option.not_isSome_iff_eq_none.1 fun h => Bool.false_ne_true (pointer.trans h)
    cases hD : placement.pointerDigits <;>
      simp [hP, hD] at bounded <;> subst bounded <;>
      simp [Spec.Placement.expandedCoefficients, Spec.Placement.pointerReadEntries, basePlacement,
        hI, Full.NativeLayout.coefficientEntries, Full.NativeLayout.widths,
        Spec.Placement.widths]
  | some widths =>
    obtain ⟨reservation, hI⟩ : ∃ reservation, placement.integer = some reservation := by
      rw [hP] at pointer
      exact Option.isSome_iff_exists.1 pointer.symm
    obtain ⟨count, hc⟩ := balanced widths hP
    have same := balancedWidths_length hc
    cases hD : placement.pointerDigits <;>
      simp [hP, hD, Full.PortCharges.add] at bounded <;> subst bounded <;>
      simp [Spec.Placement.expandedCoefficients, Spec.Placement.pointerReadEntries, basePlacement,
        hI, hP, Full.NativeLayout.coefficientEntries, Full.NativeLayout.widths,
        Spec.Placement.widths, Spec.adviceLayout, Full.integerPointerCharges, same]

/-! ### Today's placement check -/

/-- **On today's configurations the placement mirror selects a placement that today's check
admits.** Unproved: `Full.Epoch1.Mirrors` keeps the allocator abstract, so header admission says
only that the mirror chose the placement and that it passes the full placement check. Today's
check adds two things that no lemma derives from those. First, `selectedPlacement`, today's model
of the same allocation, returns the projected placement. Second, every rectangle avoids the native
columns or lies above the trace rows, where the full check asks this only on a native layout of
one sheet. Rust runs one allocation for both and does not recheck its output.

Read `TodayPlacementLaw mirrors`: for every shape in scope that passes header admission at a
placement, today's placement check admits the projected placement at every final PC.

`crates/binary-jolt-verifier/src/statement.rs:268` (`FamilyDescriptor::with_retained_layout`),
`crates/binary-jolt-verifier/src/statement/integer.rs:52`
(`FamilyDescriptor::with_integer_capacities`),
`crates/binary-jolt-arith/src/family/segments.rs:335` (`Placement::from_admitted_rects`) -/
def TodayPlacementLaw (mirrors : Full.Epoch1.Mirrors) : Prop :=
  ∀ (core : Spec.Epoch1.Shape) (placement : _root_.BinaryJoltQed.Full.Placement)
    (plan : Option _root_.BinaryJoltQed.Full.JointPlan),
    core.configuration.InScope = true → (shapeOf core placement plan).HeaderAdmitted mirrors →
    ∀ finalPc : UInt64, Spec.Epoch1.PlacementAdmitted core.registration
      ((shapeOf core placement plan).core.header finalPc) core.logKBytecode
      (basePlacement placement)

namespace Instance

variable (x : Instance (fullSet core.configuration) oracle (shapeOf core placement plan))

/-- The public rows of the program, with no RAM. -/
abbrev rows : Protocol.Tables.PublicRows 0 x.frame.logKBytecode :=
  x.publicProgram.rows.toRows x.frame.metadata.pcBase x.frame.logKBytecode

/-- The public rows of the run, with the program's initial RAM. -/
abbrev runRows : Protocol.Tables.PublicRows x.frame.logKRam x.frame.logKBytecode :=
  x.frame.pub x.publicProgram.rows (imageMemory x.publicProgram.image)

/-- The run's rows have the program's PC range. -/
theorem runRows_pcRange : x.runRows.PcRangeFits :=
  ⟨x.publicProgram.pcRange.aligned, x.publicProgram.pcRange.fits⟩

/-- A row that the run's rows store is stored by the program's rows: the two agree on every
bytecode field. -/
theorem storesRow_rows {k : Fin (2 ^ x.frame.logKBytecode)} {row : BytecodeRow}
    (stores : Constraints.Run.StoresRow core.configuration x.runRows k row) :
    Constraints.Run.StoresRow core.configuration x.rows k row :=
  ⟨stores.valid, stores.variant, stores.shiftKind, stores.accessKind, stores.keyKind,
    stores.branch, stores.store, stores.rs1_lt, stores.rs2_lt, stores.rd_lt, stores.rs1,
    stores.rs2, stores.rd, stores.imm, stores.pcImm⟩

/-- **The public rows are the lowering of the public source.** Each valid row stores the lowered
row of the instruction at its PC, and each instruction has a row at its PC that stores its
lowered row. The PC range makes the row at a PC unique.
`crates/binary-jolt-arith/src/bytecode/lower.rs:383` (`Bytecode::place_sorted`) -/
theorem lowersTo_rows :
    LowersTo (fullSet core.configuration) core.configuration
      x.frame.lowestAddress.toBitVec x.publicProgram.source x.rows where
  lists k valid := by
    have source := x.publicProgram.sourceProgram
    obtain ⟨i, listed⟩ := Option.isSome_iff_exists.mp
      (source.listed _ k (rowIndex_pc x.runRows_pcRange k) valid)
    obtain ⟨k', row, found, lower, stores⟩ := source.lowers _ i listed
    obtain rfl := Option.some.inj (found.symm.trans (rowIndex_pc x.runRows_pcRange k))
    exact ⟨i, row, listed, lower, x.storesRow_rows stores⟩
  covers pc i listed := by
    obtain ⟨k, row, found, lower, stores⟩ := x.publicProgram.sourceProgram.lowers pc i listed
    exact ⟨k, row, pc_of_rowIndex x.runRows_pcRange found, lower, x.storesRow_rows stores⟩

/-- **The public rows satisfy the codec identities.** Invalid rows are zero, which the public
program records. Every valid row stores the lowered row of a `fullSet` instruction, and those
rows pass the codec checks. The window clause needs at most $2^{28}$ rows, which the layout
exponent check gives.
`crates/binary-jolt-arith/src/codec.rs:134` (`Codec::encode`),
`crates/binary-jolt-verifier/src/program.rs::PublicProgram::new` -/
theorem rowsEncoded :
    Protocol.Configured.RowsEncoded core.configuration x.frame.lowestAddress.toBitVec x.rows := by
  have passes := fullSet_lowersCodecRows core.configuration
  have lowers := x.lowersTo_rows
  have small : x.frame.logKBytecode ≤ 28 := by
    have range := x.admitted.layout.2
    rw [x.bytecodeExponent]
    simp only [_root_.BinaryJoltQed.Full.layoutExponentsAdmitted,
      _root_.BinaryJoltQed.Full.maxLogBytecode, Bool.and_eq_true, decide_eq_true_eq] at range
    exact Nat.le_of_ble_eq_true range.1.1.2
  exact ⟨x.publicProgram.invalidZero,
    fun _ valid => (kinds_registers passes lowers valid).1,
    fun _ valid => (kinds_registers passes lowers valid).2,
    fun _ q valid => (target_window passes lowers small valid).1 q,
    fun _ valid => (target_window passes lowers small valid).2⟩

/-- **Every valid row is a configured source row.** Under a base configuration every listed
instruction is an RV64IM instruction. Its row is the configured lowering at the row's PC, and its
offset is even, since its bytes at that PC decode to it.
`crates/binary-jolt-arith/src/bytecode/lower.rs::family_row`,
`crates/binary-jolt-isa/src/decode.rs:10` (`decode_instruction`) -/
theorem configuredSourceRows (base : BaseConfiguration core.configuration) :
    ConfiguredSourceRows core.configuration x.frame.lowestAddress.toBitVec x.rows := by
  have lifted := x.publicProgram.sourceProgram
  rw [← liftProgram_baseProgram base x.publicProgram.source] at lifted
  have source := sourceProgram_of_liftProgram lifted
  intro k valid
  obtain ⟨i, listed⟩ := Option.isSome_iff_exists.mp
    (source.listed _ k (rowIndex_pc x.runRows_pcRange k) valid)
  obtain ⟨k', row, found, lower, stores⟩ := source.lowers _ i listed
  obtain rfl := Option.some.inj (found.symm.trans (rowIndex_pc x.runRows_pcRange k))
  obtain ⟨_, _, _, _, _, _, _, _, _, decodes, _⟩ := source.decodes _ i listed
  exact ⟨i, row, evenOffset_of_sourceDecodes decodes, lower, x.storesRow_rows stores⟩

/-- **Full header admission at a plain shape gives the placement, budget and codec fields of
`Projects`.** The four layout fields (`scope`, `widths`, `layout`, `trace`) are premises. The
placement clause comes from `TodayPlacementLaw`. Everything else is derived:

* the native sheets, digits and committed row exponent from the compiled geometry check, since
  the projected placement has the same native chunk counts and committed sheets;
* the tiles, expanded coefficients and pointer reads from the resources of the full placement,
  which in scope are today's counts at the projected placement (`boundOf_inScope`);
* the codec fields from the public source (`rowsEncoded`, `configuredSourceRows`).

`crates/binary-jolt-verifier/src/admission/descriptor/domain.rs:390`
(`RegistrationDescriptor::check_compiled_geometry`),
`crates/binary-jolt-verifier/src/program.rs::PublicProgram::new` -/
theorem projects_of_headerAdmitted {mirrors : Full.Epoch1.Mirrors}
    (header : (shapeOf core placement plan).HeaderAdmitted mirrors)
    (law : TodayPlacementLaw mirrors) (scope : core.configuration.InScope = true)
    (widths : layoutOf core.logKBytecode core.logKRam.toNat = some x.frame.widths)
    (layout : Protocol.ExponentRange core.logT x.frame.widths ∧
      LayoutFacts core.logKBytecode core.logKRam.toNat x.frame.widths)
    (trace : core.logT ≤ 31) : x.Projects := by
  obtain ⟨sheets, digits, committed, bound, bounded, tiles, coefficients, reads⟩ :=
    geometryAdmitted_parts header.geometry
  have valid := header.placementValid
  obtain ⟨tilesEq, coefficientsEq, readsEq⟩ :=
    boundOf_inScope scope header.records.2 valid.integerPointer valid.integerPointerWidths bounded
  refine
    { scope := scope
      widths := widths
      layout := layout
      trace := trace
      nativeSheets := ?_
      digits := digits
      committed := committed
      tiles := ?_
      coefficients := coefficientsEq ▸ coefficients
      reads := readsEq ▸ reads
      placement := law core placement plan scope header x.frame.finalPc
      encoded := x.rowsEncoded
      sourceRows := x.configuredSourceRows (baseConfiguration_of_inScope scope) }
  · rw [basePlacement_nativeLogSheets]
    exact sheets
  · have fewer : (basePlacement placement).rects.length ≤ placement.allRects.length := by
      simp only [basePlacement, List.length_map, List.length_append,
        _root_.BinaryJoltQed.Full.Placement.allRects]
      omega
    exact le_trans fewer (tilesEq ▸ tiles)

end Instance

end BinaryJoltQed.Spec.Full.Epoch1
