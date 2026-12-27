import BinaryJoltQed.Piop.Stages.Sail.InstanceLink
import BinaryJoltQed.Piop.Stages.Zicclsm.Encoding
import BinaryJoltQed.Piop.Stages.Zicclsm.Sail.FitsCapacity

/-!
# The admitted context of a mask-2 public instance

The mask-2 stage layer runs the `RV64I_Zicclsm` PIOP over a `ZicclsmAdmitted` context, while the
public relation `Spec.Epoch1.HaltingSailRun` is stated over an epoch-1 instance
`Spec.Epoch1.Instance s`. This file states when the two describe the same proof
(`ZicclsmAdmittedMatchesInstance`) and derives from that match the census premise of
`zicclsm_fitsCapacity`.

Beyond the fields of the plain RV64I match (`AdmittedMatchesInstance`), a mask-2 context carries
the public tables of the crossing families: the occupancy, the class census, the rank count and
the placement of each family's rectangles. Admission reads all four off the header's record
entries and the selected placement, and the match says that the context holds exactly these.

## Main definitions

* `straddleCensusOf`, `straddleRanksOf`, `straddleOccupancyOf`: the census, the rank count and
  the record dimension of each crossing family, read off the header's record entries.
* `straddlePlacementOf`: the rectangles of each crossing family, cut from the selected
  placement.
* `ZicclsmStatementReads`: a verifier statement carries the data of a configured statement.
* `ZicclsmAdmittedMatchesInstance`: a mask-2 admitted context matches a mask-2 instance.

## Main statements

* `ZicclsmAdmittedMatchesInstance.pub_transport`: the admitted public rows are the base's.
* `ZicclsmAdmittedMatchesInstance.protectedWords_eq`: the protected words are the base's.
* `ZicclsmAdmittedMatchesInstance.censusMatchesHeader_of_matches`: the census premise of
  `zicclsm_fitsCapacity`.
* `ZicclsmAdmittedMatchesInstance.noWideZeroLoads`: a matched instance lists no wide
  destination-zero load.

## Implementation notes

The match pins the census by a field. The other fields do not determine it: `ZicclsmAdmitted`
bounds its census only by the rank count (`ZicclsmAdmitted.ranks_le`). Take one load entry of
class 0 with capacity 1 and live count 1, and a context whose census is zero: the occupancy
(`some 0`), the rank count (1), the placement and every statement field agree, and
`0 ≤ 1 ≤ 2^0` holds, but the census differs from the header's.

The statement is matched field by field (`ZicclsmStatementReads`) and not by equality with a
statement built from the instance. `ZicclsmAdmitted.statement` is a `Verifier.Statement`, whose
program must also be encoded as plain RV64I rows (`Verifier.TrustedProgram.encoded`), while
`ZicclsmAdmitted.encoded` asks for the mask-2 encoding of the same rows. The two disagree on a
destination-zero load of two, four or eight bytes (`Zicclsm/Encoding.lean`): the row of
`ld x0, 0(x1)` sets the access bit of `LOAD8_X0` at mask 2 and no access bit at mask 0. So a
matching context exists only for an instance whose rows list no such load
(`ZicclsmAdmittedMatchesInstance.noWideZeroLoads`), and a context built from an instance needs
that as a premise.
-/

namespace BinaryJoltQed.Piop.Stages

open BinaryJoltQed.Bytecode (Configuration)
open BinaryJoltQed.Protocol.Tables (PublicRows)
open BinaryJoltQed.Records.PublicTiles (Census)
open BinaryJoltQed.Piop.Straddle (Family)
open BinaryJoltQed.Spec (ConfiguredStatement)
open BinaryJoltQed.Spec.Epoch1 (Instance Shape classType crossingCells familyKind)
open BinaryJoltQed.Verifier (Statement)

/-! ## The crossing tables of a header -/

section Header

variable (records : Full.Epoch1.RecordEntries)

/-- **The class census of a crossing family**: each class's live count from the header, in
class order. A class without an entry counts zero. This is `Spec.Epoch1.PlacedHeader.census`
read from the entries alone.
`crates/binary-jolt-arith/src/family/capacity/entries.rs:322-342` (`class_tiles`) -/
def straddleCensusOf (family : Family) : Census (Fin family.flagCount) where
  order := List.finRange _
  distinct := List.nodup_finRange _
  complete := List.mem_finRange
  count h := records.liveCount (classType family h)

/-- **The rank count $R$ of a crossing family**: its reservation, the sum of its class
capacities. `crates/binary-jolt-verifier/src/statement/straddle.rs:36-48` (`straddle_table`) -/
def straddleRanksOf (family : Family) : ℕ :=
  Full.Epoch1.familyCapacity records (familyKind family)

/-- The record dimension $m = \lceil \log_2 R \rceil$ of a family, or `none` when it reserves
nothing. `RecordTable::new` rejects a zero capacity, and `RecordTable::log_records` is the bit
width of $R - 1$.
`crates/binary-jolt-verifier/src/statement/straddle.rs::FamilyDescriptor::straddle_records` -/
def straddleRecordsOf (family : Family) : Option ℕ :=
  if straddleRanksOf records family = 0 then none
  else some (Nat.clog 2 (straddleRanksOf records family))

/-- **The occupancy of a header**: the record dimension of each declared family. -/
def straddleOccupancyOf : ZicclsmOccupancy :=
  ⟨straddleRecordsOf records .load, straddleRecordsOf records .store⟩

theorem straddleOccupancyOf_records (family : Family) :
    (straddleOccupancyOf records).records family = straddleRecordsOf records family := by
  cases family <;> rfl

end Header

/-- A placement rectangle as a straddle rectangle. -/
def straddleRectOf (rect : Spec.Rect) : StraddleRect :=
  ⟨rect.column, rect.row, rect.logColumns, rect.logRows⟩

/-- **The rectangles of the crossing families**: the selected placement's rectangles in order,
one per segment piece of `crossingCells`, the load family's first. A mask-2 placement has no
Keccak or binary rectangle before them.
`crates/binary-jolt-verifier/src/statement/straddle.rs:111-135` (`placed_straddles`) -/
def straddlePlacementOf (s : Shape) : ZicclsmPlacement where
  logCommittedSheets := s.placement.logSheets
  rects family :=
    let pieces := fun f =>
      (crossingCells s.logT s.logKRam.toNat (straddleRanksOf s.records f) f).length
    let skip := match family with
      | .load => 0
      | .store => pieces .load
    ((s.placement.rects.drop skip).take (pieces family)).map straddleRectOf

/-! ## The match -/

/-- **A verifier statement carries the data of a configured statement**: the program's
dimensions, addresses, rows and image, and the device fields. The remaining fields of a
`Verifier.TrustedProgram` are propositions or follow from these (`digest_eq`, `extent_eq`). -/
structure ZicclsmStatementReads (st : Statement) {cfg : Configuration}
    (cst : ConfiguredStatement cfg) : Prop where
  /-- The bytecode exponent. -/
  logKBytecode : st.program.logKBytecode = cst.program.logKBytecode
  /-- The PC base. -/
  pcBase : st.program.pcBase = cst.program.pcBase
  /-- The entry PC. -/
  entryPc : st.program.entryPc = cst.program.entryPc
  /-- The lowest RAM address. -/
  lowestAddress : st.program.lowestAddress = cst.program.lowestAddress
  /-- The packed rows. -/
  rows : st.program.rows = cst.program.rows
  /-- The image. -/
  image : st.program.image = cst.program.image
  /-- The memory layout. -/
  memoryLayout : st.memoryLayout = cst.memoryLayout
  /-- The public inputs. -/
  inputs : st.inputs = cst.inputs
  /-- The public outputs. -/
  outputs : st.outputs = cst.outputs
  /-- The panic bit. -/
  panic : st.panic = cst.panic

variable {s : Shape} (i : Instance s)

/-- **A mask-2 admitted context matches a mask-2 instance** when it carries the instance's
statement, the base's chunk widths and I/O indices, the shape's trace exponent and the
instance's final PC, and the crossing tables that admission reads off the header and the
selected placement: the occupancy, the class census, the rank counts and the rectangles.
`crates/binary-jolt-verifier/src/statement.rs::CheckedInputs::check_finish`,
`crates/binary-jolt-verifier/src/statement/straddle.rs:36-56` -/
structure ZicclsmAdmittedMatchesInstance (adm : ZicclsmAdmitted) : Prop where
  /-- The configuration is `RV64I_Zicclsm`. -/
  configuration : s.configuration = zicclsmConfiguration
  /-- The admitted statement carries the base's statement. -/
  statement : ZicclsmStatementReads adm.statement i.base.statement
  /-- The admitted chunk widths are the base's. -/
  widths : adm.widths = i.base.widths
  /-- The admitted I/O word indices are the base's. -/
  io : adm.io = i.base.io
  /-- The admitted trace exponent is the shape's. -/
  logT : adm.layout.logT = s.logT
  /-- The admitted final PC is the instance's. -/
  finalPc : adm.header.finalPc = i.finalPc
  /-- The occupancy is the one the header's capacities give. -/
  occupancy : adm.occupancy = straddleOccupancyOf s.records
  /-- The census is the header's class census.
  `crates/binary-jolt-verifier/src/stages/reduce/ports/family.rs:71-85` (`TileTable::straddle`) -/
  census : adm.census = straddleCensusOf s.records
  /-- The rank counts are the header's reservations. -/
  ranks : adm.ranks = straddleRanksOf s.records
  /-- The rectangles are those of the selected placement. -/
  placement : adm.placement = straddlePlacementOf s

namespace ZicclsmAdmittedMatchesInstance

variable {i} {adm : ZicclsmAdmitted} (m : ZicclsmAdmittedMatchesInstance i adm)
include m

/-- A matching context has the base's lowest address. -/
theorem lowestAddress_eq : adm.lowestAddress = i.base.lowestAddress :=
  m.statement.lowestAddress

/-- A matching context has the base's panic bit. -/
theorem panic_eq : adm.statement.panic = i.base.statement.panic :=
  m.statement.panic

/-- A matching context has the base's final PC. -/
theorem finalPc_eq_base : adm.header.finalPc = i.base.finalPc :=
  m.finalPc.trans (admitBase_fields i.checked).2.2.1.symm

/-- A matching context has the base's RAM exponent. -/
theorem logKRam_eq : adm.layout.logKRam = i.base.logKRam :=
  congrArg Protocol.Tables.logKRam m.widths

/-- A matching context has the base's bytecode exponent. -/
theorem logKBytecode_eq : adm.layout.logKBytecode = i.base.logKBytecode :=
  adm.logKBytecode_eq.trans m.statement.logKBytecode

/-- The public rows of the admitted statement are the base's public rows, at the base's
exponents. -/
private theorem statementPublicRows_eq :
    statementPublicRows adm.statement adm.io adm.header.finalPc i.base.logKRam
      i.base.logKBytecode = i.base.pub := by
  have st := m.statement
  delta statementPublicRows statementImageWord statementInputWord statementOutputWord
    Spec.BaseAdmitted.pub Spec.BaseAdmitted.initialRam Spec.BaseAdmitted.ioMask
    Spec.BaseAdmitted.valIo Spec.BaseAdmitted.imageWord Spec.BaseAdmitted.inputWord
    Spec.BaseAdmitted.outputWord
  dsimp only
  rw [st.rows, st.pcBase, st.entryPc, st.image, st.inputs, st.outputs, m.io, m.finalPc_eq_base]
  rfl

/-- **Transport of the public rows.** Any statement about the public rows holds at a matching
context exactly when it holds at the instance's base. -/
theorem pub_transport (P : (a b : ℕ) → PublicRows a b → Prop) :
    P _ _ adm.pub ↔ P _ _ i.base.pub := by
  have key : ∀ a b, a = i.base.logKRam → b = i.base.logKBytecode →
      (P a b (statementPublicRows adm.statement adm.io adm.header.finalPc a b) ↔
        P _ _ i.base.pub) := by
    rintro _ _ rfl rfl
    rw [m.statementPublicRows_eq]
  rw [adm.pub_eq]
  exact key _ _ m.logKRam_eq m.logKBytecode_eq

/-- A matching context has the base's protected words: both are `ProtectedWords::new` of the
same layout, PC base, extent and RAM size.
`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::RamProtection::draw` -/
theorem protectedWords_eq : adm.protectedWords = i.base.protectedWords := by
  have h := adm.protectedOf
  have extent : adm.statement.program.rows.extent = i.base.statement.program.extent := by
    rw [m.statement.rows]
    rfl
  rw [m.statement.memoryLayout, m.statement.pcBase, extent, m.logKRam_eq] at h
  exact Except.ok.inj (h.symm.trans i.base.protectedOf)

/-- **The census premise of `zicclsm_fitsCapacity`.** A matching context's census of each
declared crossing family is the header's: the live count of class `h` is the header's live count
of the record type of `h`.
`crates/binary-jolt-arith/src/family/capacity/entries.rs:322-342` (`class_tiles`) -/
theorem censusMatchesHeader_of_matches : adm.CensusMatchesHeader i.header := by
  intro family _ _ h
  rw [m.census]
  rfl

/-- **A matched instance lists no wide destination-zero load.** No valid public row of the base
selects `LOAD2_X0`, `LOAD4_X0` or `LOAD8_X0`, since the admitted rows carry both the mask-0 and
the mask-2 encoding (`ZicclsmAdmitted.noWideZeroLoads`).
`crates/binary-jolt-arith/src/configuration.rs::Configuration::access_kinds` -/
theorem noWideZeroLoads : NoWideZeroLoads i.base.pub :=
  (m.pub_transport fun _ _ pub => NoWideZeroLoads pub).mp adm.noWideZeroLoads

/-- The record dimension of each family of a matching context is the header's. -/
theorem records_eq (family : Family) :
    adm.occupancy.records family = straddleRecordsOf s.records family := by
  rw [m.occupancy, straddleOccupancyOf_records]

end ZicclsmAdmittedMatchesInstance

end BinaryJoltQed.Piop.Stages
