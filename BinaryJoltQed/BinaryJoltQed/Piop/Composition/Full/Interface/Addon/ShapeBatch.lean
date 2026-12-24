import BinaryJoltQed.Piop.Composition.Full.Interface.Addon.ShapeAddons

/-!
# The port batch of a shape with no Keccak and no Xbigint

This file builds the port batch of a full shape (`FullPortBatch`) for an admitted shape whose
header lists no Keccak and no Xbigint record, with both of its laws proved: the add-on claims are
the shape's parts (`shapeAddons`), and the port families are the crossing families
(`crossingContracts`). Its scheduled port batch is then exactly priced by the ledger's rows
(`shapePortBatch_exactlyPricedBy`, and `shapePortBatch_exactlyPricedBy_of_none` with no binary
product).

## Main definitions

* `shapeAddons`: the add-on claims of the shape.
* `shapePortBatch`: the port batch of the shape.

## Main results

* `shapePortBatch_exactlyPricedBy`, `shapePortBatch_exactlyPricedBy_of_none`: its scheduled port
  batch is exactly priced.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full

open Interactive Verifier.Transcript
open Ledger.Full (FullShape)
open Binary (BinaryView DigitPointer BinaryHost)
open Schedule (Addon AddonClaims BytecodeStatement ScheduledPortBatchOutput familyOccupied)
open Reduce.Ports.Epoch1 (Tables Input)
open Spec.Full.Epoch1 (Shape LedgerInputParts)

variable {B : OracleBundle} {view : BinaryView B} {outerSpec joinSpec spec : OracleProtocolSpec}
  {digits : DigitPointer B view.logT} {writes : Bool} {mirrors : Full.Epoch1.Mirrors} {s : Shape}

/-- With no Keccak record, the full shape has no Keccak partition. -/
theorem ledgerShape_keccak (inputs : Spec.Full.Epoch1.LedgerInputs)
    (keccak : familyOccupied s .keccak = false) : (s.ledgerShape inputs).keccak = none := by
  simp only [Shape.ledgerShape, keccak, Bool.false_eq_true, ↓reduceIte]

/-- With no Xbigint record, the full shape has no Xbigint class. -/
theorem ledgerShape_bigint (inputs : Spec.Full.Epoch1.LedgerInputs)
    (bigint : familyOccupied s .bigint = false) : (s.ledgerShape inputs).bigint = none := by
  simp only [Shape.ledgerShape, bigint, Bool.false_eq_true, ↓reduceIte]

/-- At an admitted shape, a listed GF product has Xgf128 enabled. -/
theorem gf_enabled (admitted : s.HeaderAdmitted mirrors) :
    s.ledgerBase.gf.isSome → Addon.xgf128.enabled s.configuration = true :=
  enabled_of_product (k := .gfMultiply) admitted.records.2

/-- At an admitted shape, a listed CL product has Zbc enabled. -/
theorem cl_enabled (admitted : s.HeaderAdmitted mirrors) :
    s.ledgerBase.cl.isSome → Addon.zbc.enabled s.configuration = true :=
  enabled_of_product (k := .carrylessMultiply) admitted.records.2

/-- **The add-on claims of an admitted shape with no Keccak and no Xbigint**: the M table's
record member, the CL product's own record member when both products are listed, and the record
slot of the listed products.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:171` (the hosts before the ports) -/
def shapeAddons (admitted : s.HeaderAdmitted mirrors)
    (binary : BinaryHost view (view.recordDrawCount digits writes) outerSpec joinSpec spec)
    (m : MTableMember B (BytecodeStatement binary) s.ledgerBase.reserved)
    (p : SecondProductMember B (BytecodeStatement binary) s.ledgerBase.gf s.ledgerBase.cl) :
    AddonClaims (O := B) s.configuration (BytecodeStatement binary) :=
  AddonClaims.ofParts (addonParts m p)
    (addonParts_off (m_enabled_of_reserved admitted) (cl_enabled admitted) m p)
    (productSlot _ _ (gf_enabled admitted) (cl_enabled admitted))

section Value

variable (parts : LedgerInputParts) (admitted : s.HeaderAdmitted mirrors)
  (keccak : familyOccupied s .keccak = false) (bigint : familyOccupied s .bigint = false)
  {I σ : Type}
  (binary : BinaryHost view (view.recordDrawCount digits writes) outerSpec joinSpec spec)
  (dims : ∀ g ∈ s.ledgerBase.gf.or s.ledgerBase.cl, view.logRecords = g.recordBits ∧
    digits.layout.digitCount = g.digits)
  (m : MTableMember B (BytecodeStatement binary) s.ledgerBase.reserved)
  (p : SecondProductMember B (BytecodeStatement binary) s.ledgerBase.gf s.ledgerBase.cl)
  (tables : B.Data → Tables s.crossingGeometry)
  (input : BytecodeStatement binary → Input s.crossingGeometry)
  (bytecode : 0 < s.logKBytecode)
  (native : BytecodeStatement binary →
    Hosted.NativePart B (bytecodeNativeShape (s.ledgerShape (s.ledgerInputs parts)) bytecode))
  (nativeTargets : BytecodeStatement binary → Fin 1 → F128)
  (stmtOf : I → σ → BytecodeStatement binary)
  (merge : σ → ScheduledPortBatchOutput (shapeAddons admitted binary m p)
    (crossingContracts s.crossingGeometry tables input)
    ((shapePortFamilies s parts).map Prod.fst) s.ledgerBase.committed
    (shape := bytecodeNativeShape (s.ledgerShape (s.ledgerInputs parts)) bytecode) → σ)

/-- **The port batch of an admitted shape with no Keccak and no Xbigint**, with both laws proved.

The parameters are what no definition of the shape fixes, and each is a Rust verifier input.
* `view`, `outerSpec`, `joinSpec`, `spec`, `digits`, `writes`, `binary`: the binary segment
  that hands the batch its statement, with its record view and committed pointer
  (`crates/binary-jolt-verifier/src/stages/link/binary.rs::shapes`).
* `dims`: the view and pointer have the dimensions of the product that holds the record slot.
  `onPlacedFamily_dimensions` proves it for the view of a placed family.
* `m`: the M record check of a reserved table, `cycles.integer`
  (`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:177`).
* `p`: the CL product's record check when both products are listed, one of `products`
  (`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:181`).
* `tables`, `input`: the crossing families' committed rows and the points and weights handed to
  their contracts, the port hosts `ports`
  (`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:192`,
  `crates/binary-jolt-verifier/src/stages/reduce/ports/batch/carrier.rs:254`, `FamilyInput`).
* `bytecode`: the program table has at least two rows.
* `native`, `nativeTargets`: the bytecode batch's own claim and its target
  (`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs:501`, `reduce_in`).
* `stmtOf`, `merge`: the batch's statement from the earlier stages' value, and the value passed
  on after it (`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs:184`,
  `prepare_ports_stream`). -/
def shapePortBatch :
    FullPortBatch (s.ledgerShape (s.ledgerInputs parts)) I B σ where
  view := view
  outerSpec := outerSpec
  joinSpec := joinSpec
  spec := spec
  digits := digits
  writes := writes
  cfg := s.configuration
  binary := binary
  addons := shapeAddons admitted binary m p
  contracts := crossingContracts s.crossingGeometry tables input
  ids := (shapePortFamilies s parts).map Prod.fst
  bytecode := bytecode
  native := native
  nativeTargets := nativeTargets
  stmtOf := stmtOf
  merge := merge
  addon_members :=
    addonMembersOf_products (ledgerShape_keccak (s.ledgerInputs parts) keccak)
      (ledgerShape_bigint (s.ledgerInputs parts) bigint) (gf_enabled admitted)
      (cl_enabled admitted) m p
      (addonParts_off (m_enabled_of_reserved admitted) (cl_enabled admitted) m p) dims
  port_families := portFamiliesOf_crossings s parts keccak bigint tables input

include keccak bigint dims native nativeTargets stmtOf merge in
/-- **The scheduled port batch of an admitted shape with no Keccak and no Xbigint is exactly
priced** by the rows of the port parameters and the batch, for both kinds of program. Its only
premises are those of the value: no law is assumed. -/
theorem shapePortBatch_exactlyPricedBy :
    ExactlyPricedBy (FullShape.stageRows (s.ledgerShape (s.ledgerInputs parts)) .portParameters ++
        FullShape.stageRows (s.ledgerShape (s.ledgerInputs parts)) .memoryBytecode)
      (Schedule.scheduledPortBatchSpec (shapeAddons admitted binary m p)
        (crossingContracts s.crossingGeometry tables input)
        ((shapePortFamilies s parts).map Prod.fst) s.ledgerBase.committed
        (shape := bytecodeNativeShape (s.ledgerShape (s.ledgerInputs parts)) bytecode)) :=
  (shapePortBatch parts admitted keccak bigint binary dims m p tables input bytecode native
    nativeTargets stmtOf merge).scheduledPortBatch_exactlyPricedBy

/-- With neither binary product listed, the add-on claims of the shape host no record member. -/
theorem shapeAddons_record (gf : s.ledgerBase.gf = none) (cl : s.ledgerBase.cl = none) :
    (shapeAddons admitted binary m p).record = none :=
  productSlot_none gf cl (gf_enabled admitted) (cl_enabled admitted)

/-- **With no binary product, the scheduled port batch of an admitted shape with no Keccak and
no Xbigint is exactly priced** by the rows of the port parameters and the batch, with the wire
written over the add-ons' own shapes, for both kinds of program. -/
theorem shapePortBatch_exactlyPricedBy_of_none (gf : s.ledgerBase.gf = none)
    (cl : s.ledgerBase.cl = none) :
    ExactlyPricedBy (FullShape.stageRows (s.ledgerShape (s.ledgerInputs parts)) .portParameters ++
        FullShape.stageRows (s.ledgerShape (s.ledgerInputs parts)) .memoryBytecode)
      (noRecordPortBatchSpec (shapePortBatch parts admitted keccak bigint binary dims m p tables
        input bytecode native nativeTargets stmtOf merge).toStage) :=
  (shapePortBatch parts admitted keccak bigint binary dims m p tables input bytecode native
    nativeTargets stmtOf merge).scheduledPortBatch_exactlyPricedBy_of_none
    (shapeAddons_record admitted binary m p gf cl)

end Value

end BinaryJoltQed.Piop.Composition.Full
