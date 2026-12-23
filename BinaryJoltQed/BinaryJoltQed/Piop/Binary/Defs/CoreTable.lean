import BinaryJoltQed.Piop.Binary.Defs.Roles
import BinaryJoltQed.Piop.Memory.Bytecode.Defs.Configured
import BinaryJoltQed.Piop.Reduce.Cycles.Defs.Table
import BinaryJoltQed.Protocol.Constraints.Bitness

/-!
# What a binary product reads from the core's committed table

The core of the verifier commits one table of cells, read through `Reduce.Cycles.TableView`:
`cells data j z` is the cell of cycle `j` and committed column `z`. Sheet zero, the first 256
columns, holds the RV64I trace. This file reads the two things a binary family needs from it.

* **The trace sources.** A binary product gathers the words `Rs1Value`, `Rs2Value`,
  `RdPreValue`, `RdOut` and `Imm`, the scalar `ADVICE`, and for Xgf128 the reflected high words.
  These are the epoch-1 native tables of `Protocol/Tables`, evaluated on sheet zero. They are
  the router's cycle values that Rust's `SourceId::native_claim` reads. The reflected high words
  have no Lean table yet (`VirtualPolynomial.table` maps them to `none`), so the reader takes
  them as an input.
* **The committed cells.** `TableView.cellTable` reads each cell as a bit, by column and then
  row, as `Full.Rect.cell` numbers them. A placed family takes it as its `table`.

## Main definitions

* `TraceSources`: the core table, the configured bytecode and the reflected high words.
* `TraceSources.bits`, `TraceSources.wordTable`, `TraceSources.adviceTable`,
  `TraceSources.source`: sheet zero and the source tables read from it.
* `TraceSources.TraceBoolean`, `TraceSources.ReflectedBoolean`: sheet zero, and the reflected
  high words, hold bits.
* `BinaryView.ofTrace`: the base view whose sources are those tables.
* `TableView.cellTable`, `TableView.CellsBoolean`: the committed cells as bits, and the premise
  that every cell is a bit.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Binary

open Interactive Verifier Verifier.Transcript
open Reduce.Cycles (TableView)
open VirtualOperands (SourceId Weight)

/-- **What the trace sources of a binary product are read from.**

How to read it: `table` is the core's committed table. `bytecode` is the configured program,
which gives the public rows that the native tables fetch. `reflected data r i j` is bit `i` at
cycle `j` of the reflected high word of `Rs1` (`r = 0`), `Rs2` (`r = 1`) or `RdPre` (`r = 2`).

Why `reflected` is an input: Rust reads the three words as `Rs1HiValue`, `Rs2HiValue` and
`RdHiPreValue`. Each is a register read at the register address with bit zero flipped, gated by
the pair tag. The Lean development has no table for them or for the tag yet.
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs:304` (`SourceId::native_claim_with_high`),
`crates/binary-jolt-verifier/src/claims/registers_read_checking.rs:167` (`output_expression`) -/
structure TraceSources (admitted : Admitted) (O : OracleBundle) where
  /-- The core's committed table. -/
  table : TableView admitted O
  /-- The configured program whose rows the native tables fetch. -/
  bytecode : Memory.Bytecode.NativeConfiguration admitted
  /-- The reflected high words of `Rs1`, `Rs2` and `RdPre`, by word bit and cycle. -/
  reflected : O.Data → Fin 3 → Fin 64 → Fin (2 ^ admitted.logT) → F128

namespace TraceSources

variable {admitted : Admitted} {O : OracleBundle} (sources : TraceSources admitted O)

/-- Sheet zero has 256 columns, so it fits among the committed columns. -/
theorem sheetZero_le (view : TableView admitted O) : 256 ≤ 256 * 2 ^ view.logCommittedSheets :=
  Nat.le_mul_of_pos_right 256 (Nat.two_pow_pos _)

/-- **Sheet zero of the core table**: the cell of cycle `j` and trace column `y < 256`. -/
def bits (data : O.Data) : Fin (2 ^ admitted.logT) → Fin 256 → F128 :=
  fun j y => sources.table.cells data j (Fin.castLE (sheetZero_le sources.table) y)

/-- **The word sources on the Boolean cube**: bit `i` at cycle `j` of each word source. A source
that no binary product gathers reads zero.

How to read it: `Rs1Value`, `Rs2Value`, `RdPreValue` and `Imm` are the native tables `Rs1`,
`Rs2`, `RdPre` and `Imm` on sheet zero. `RdOut` is `RdPre + Inc`, as Rust decomposes it.
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs:317` (`SourceId::native_claim_with_high`),
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs:165` (`SourceId::affine`) -/
def wordTable (data : O.Data) (source : SourceId) (i : Fin 64) (j : Fin (2 ^ admitted.logT)) :
    F128 :=
  let widths := admitted.widths
  let bits := sources.bits data
  let rows := sources.bytecode.pub
  match source with
  | .rs1Value => Protocol.Tables.rs1 widths bits rows i j
  | .rs2Value => Protocol.Tables.rs2 widths bits rows i j
  | .rdPreValue => Protocol.Tables.rdPre widths bits rows i j
  | .rdOut => Protocol.Tables.rdPre widths bits rows i j + Protocol.Tables.incTable bits i j
  | .imm => Protocol.Tables.imm widths bits rows i j
  | .rs1Hi => sources.reflected data 0 i j
  | .rs2Hi => sources.reflected data 1 i j
  | .rdPreHi => sources.reflected data 2 i j
  | _ => 0

/-- **The `ADVICE` selector at each cycle**: the fetch of the program's advice-row indicator.
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs:328` (`SourceId::native_claim_with_high`)
-/
def adviceTable (data : O.Data) (j : Fin (2 ^ admitted.logT)) : F128 :=
  Protocol.Tables.fetch admitted.widths (sources.bits data)
    (Memory.Bytecode.adviceRowTable sources.bytecode) j

/-- **The trace table of each source**, by cycle and then word bit.

How to read it: a word source is its word table at bits below 64 and zero from bit 64 on. A
scalar source, here only `ADVICE`, is constant in the bit. Every cycle past the trace reads
zero.
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs:248` (`SourceId::shape`) -/
def source (data : O.Data) (source : SourceId) : Weight F128 :=
  fun cycle bit =>
    if hCycle : cycle < 2 ^ admitted.logT then
      match source with
      | .advice => sources.adviceTable data ⟨cycle, hCycle⟩
      | _ =>
        if hBit : bit < 64 then sources.wordTable data source ⟨bit, hBit⟩ ⟨cycle, hCycle⟩
        else 0
    else 0

/-- **Sheet zero holds bits.** Every trace cell is the field element 0 or 1.

Why it is a premise: `TableView` takes the cells as field elements. The epoch-1 tables read
them from a Boolean witness, as `if cell then 1 else 0`; see `TableView.CellsBoolean`. -/
def TraceBoolean (data : O.Data) : Prop :=
  ∀ j y, Protocol.Tables.IsBit (sources.bits data j y)

/-- **The reflected high words hold bits.**

Why it is a premise: the reflected words are an input here (`TraceSources.reflected`). Rust
computes them as sums of products of bits, which stay bits over a field of characteristic two.
Lean proves that only once their table exists. -/
def ReflectedBoolean (data : O.Data) : Prop :=
  ∀ r i j, Protocol.Tables.IsBit (sources.reflected data r i j)

end TraceSources

/-- **The base view of the core's trace.** Its trace exponent is the admitted one, and its
sources are the trace sources read from the core table.

How to read it: a base view gives a placed family only its trace exponent and its sources
(`BinaryView.onPlacedFamily`). The family's view replaces the pointer too
(`BinaryView.decodedBy`). So the other fields here are placeholders: a Zbc kind, an empty
record table and zero committed words. -/
def BinaryView.ofTrace {admitted : Admitted} {O : OracleBundle}
    (sources : TraceSources admitted O) : BinaryView O where
  kind := .carryless
  logT := admitted.logT
  logRecords := 0
  live := 0
  live_le := Nat.zero_le _
  classOf _ := none
  classOf_isSome record := by simp
  source := sources.source
  pointer _ _ := 0
  committed _ _ _ := 0

end BinaryJoltQed.Piop.Binary

namespace BinaryJoltQed.Piop.Reduce.Cycles.TableView

open Interactive Verifier Verifier.Transcript

variable {admitted : Admitted} {O : OracleBundle} (view : TableView admitted O)

/-- **The committed cells as bits**, by column and then row, as `Full.Rect.cell` numbers them.
A cell is set when the table holds 1 there. A cell outside the table is unset. -/
def cellTable (data : O.Data) (cell : ℕ × ℕ) : Bool :=
  if h : cell.2 < 2 ^ admitted.logT ∧ cell.1 < 256 * 2 ^ view.logCommittedSheets then
    decide (view.cells data ⟨cell.2, h.1⟩ ⟨cell.1, h.2⟩ = 1)
  else false

/-- **Every committed cell is a bit.**

Why it is a premise: `TableView` takes the cells as field elements. The committed tables of
the epoch-1 composition read a Boolean witness, so each cell is `if cell then 1 else 0`. See
`Composition.traceView` in `Piop/Composition/Defs/Selection.lean` and `Original.table` in
`Piop/Composition/Proofs/Reduction/Original.lean`.
`crates/binary-jolt-verifier/src/verifier/commitments.rs:22` (`commitment_geometry`) -/
def CellsBoolean (data : O.Data) : Prop :=
  ∀ j z, Protocol.Tables.IsBit (view.cells data j z)

end BinaryJoltQed.Piop.Reduce.Cycles.TableView
