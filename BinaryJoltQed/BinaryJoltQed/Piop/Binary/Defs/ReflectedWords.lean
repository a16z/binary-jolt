import BinaryJoltQed.Piop.Binary.Defs.CoreTable
import BinaryJoltQed.Protocol.Defs.Bytecode

/-!
# The reflected high words of an Xgf128 pair instruction

An Xgf128 instruction names even registers, each the base of a register pair. Its high words
are the values of the odd partners. Rust reads them as `Rs1HiValue`, `Rs2HiValue` and
`RdHiPreValue`. Each is the register file read at the paired register, with the address's low
bit flipped, and gated by the row's pair tag `Tag`. This file defines the three words as Rust
derives them, from the tables the trace already has: the register selectors `Rs1Ra`, `Rs2Ra`,
`RdWa`, the register history `RegVal` and a fetch of the program's pair bit.

The protocol catalogue has no table for these words or for `Tag`
(`Protocol/Catalogue/Semantics.lean` maps them to `none`). The tables here are therefore local
to the binary products.

## Main definitions

* `pairedRegister`: the partner of a register, its index with bit zero flipped.
* `pairTag`: the fetched pair bit of the program row at each cycle.
* `reflectedSelector`: the register selectors at the paired register.
* `reflectedRead`: the three reflected high words.
* `TraceSources.ofCore`, `BinaryView.ofCore`: the trace sources whose reflected words are
  `reflectedRead`, and their base view.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Binary

open Interactive Verifier Verifier.Transcript
open Reduce.Cycles (TableView)
open Protocol.Tables (PublicRows logKRam logKBytecode)

/-- **The partner of a register**: its index with bit zero flipped. The partner of an even base
register `2t` is `2t + 1`.

How to read it: `^^^` is bitwise exclusive or on `Fin 32`.
`crates/binary-jolt-verifier/src/points.rs:20` (`reflect_register`) -/
def pairedRegister (u : Fin 32) : Fin 32 := u ^^^ 1

section Tables

variable {R : Type*} [CommRing R] {T : ℕ} (cfg : Bytecode.Configuration)
  (widths : Protocol.Layout.ChunkWidths) (bits : Fin T → Fin 256 → R)
  (pub : PublicRows (logKRam widths) (logKBytecode widths))

/-- **The pair tag at each cycle**: the pair bit of the program row that the cycle fetches.

How to read it: the row's pair bit is `Configured.rowPair`, which is Rust's `BytecodeRow::pair`
(`Configured.rowPair_iff`). The fetch sums it against the cycle's bytecode address selector.
Rust's bytecode read checks the `Tag` opening against this bit.
`crates/binary-jolt-verifier/src/public/bytecode.rs:544` (`BytecodeWeights::row_parts`),
`crates/binary-jolt-verifier/src/claims/bytecode_read.rs:135` (`BytecodeConsumer::row_value`) -/
def pairTag (j : Fin T) : R :=
  Protocol.Tables.fetch widths bits
    (fun k => Protocol.Tables.ofBool (Protocol.Configured.rowPair cfg pub k)) j

/-- **The register selectors at the paired register.** For `r = 0, 1, 2`, the selector of
`Rs1`, `Rs2` or `Rd` read at the partner of register `u`.

How to read it: `reflectedSelector r u j` is 1 when register `u` is the partner of the row's
register at cycle `j`. Rust adds each selector weight at the flipped index, in pairs.
`crates/binary-jolt-verifier/src/public/bytecode.rs:415` (`BytecodeWeights::with_lift`) -/
def reflectedSelector (r : Fin 3) (u : Fin 32) (j : Fin T) : R :=
  ![Protocol.Tables.rs1Ra widths bits pub, Protocol.Tables.rs2Ra widths bits pub,
    Protocol.Tables.rdWa widths bits pub] r (pairedRegister u) j

/-- **The reflected high words.** Bit `i` at cycle `j` of the high word of `Rs1` (`r = 0`),
`Rs2` (`r = 1`) or `RdPre` (`r = 2`): the register history at the paired register, gated by the
pair tag.

How to read it: the sum over registers `u` of the paired selector, times `RegVal` at `u`, times
the tag. When cycle `j` fetches a pair row with base register `b`, it is bit `i` of register
`b ^^^ 1` before cycle `j`. When it fetches any other row, it is zero.

Why this form: Rust's register read checking has exactly these factors in its reflected terms,
with the selector opened at the reflected address point.
`crates/binary-jolt-verifier/src/claims/registers_read_checking.rs:167` (`output_expression`) -/
def reflectedRead (r : Fin 3) (i : Fin 64) (j : Fin T) : R :=
  ∑ u : Fin 32, reflectedSelector widths bits pub r u j *
    Protocol.Tables.regVal widths bits pub u i j * pairTag cfg widths bits pub j

end Tables

/-- **The trace sources of a core table**, with the reflected high words that the table and the
program define.

How to read it: the table and program are the inputs. The reflected words are `reflectedRead`
on sheet zero, with the program's configuration and public rows. So no trace source is left as
an input. -/
def TraceSources.ofCore {admitted : Admitted} {O : OracleBundle} (core : TableView admitted O)
    (bytecode : Memory.Bytecode.NativeConfiguration admitted) : TraceSources admitted O where
  table := core
  bytecode := bytecode
  reflected data r i j :=
    reflectedRead bytecode.configuration admitted.widths
      (fun j y => core.cells data j (Fin.castLE (TraceSources.sheetZero_le core) y))
      bytecode.pub r i j

/-- **The base view of a core table and its program**: `BinaryView.ofTrace` of
`TraceSources.ofCore`. Every source it reads is a table of the core and the program. -/
abbrev BinaryView.ofCore {admitted : Admitted} {O : OracleBundle} (core : TableView admitted O)
    (bytecode : Memory.Bytecode.NativeConfiguration admitted) : BinaryView O :=
  BinaryView.ofTrace (TraceSources.ofCore core bytecode)

end BinaryJoltQed.Piop.Binary
