import BinaryJoltQed.Piop.Stages.Layout
import BinaryJoltQed.Piop.Stages.Zicclsm.Admitted

/-!
# The memory view of an admitted instance

`memory.read` and `memory.value`, and their forms with straddle ports, read three things of an
admitted proof: its layout (the trace exponent and the chunk widths), its public rows (the
program's packed rows, the initial RAM, the I/O mask and the I/O words) and its protected RAM
word intervals. They also use one admission check: `log K_ram ≥ 5`, so that the register point
`a_reg` is the top five coordinates of `a_ram`. `MemoryView` holds exactly these, so that the
same stages serve plain RV64I (`Verifier.Admitted.memoryView`) and `RV64I_Zicclsm`
(`ZicclsmAdmitted.memoryView`) with one instance record each.

## Main definitions

* `MemoryView`: the layout, the public rows, the protected words and `log K_ram ≥ 5`.
* `Verifier.Admitted.memoryView`: the view of an admitted RV64I proof, also a coercion.
* `ZicclsmAdmitted.memoryView`: the view of an admitted `RV64I_Zicclsm` proof.

## Main statements

None: the view is a record of the data the memory stages read; the stages and their statements
are in `Memory/Read.lean`, `Memory/Value.lean`, `Ports/Read.lean` and `Ports/Value.lean`.
-/

namespace BinaryJoltQed.Piop.Stages

open BinaryJoltQed.Protocol

/-- **What the memory stages read of an admitted proof**: the layout, the public rows at its
address exponents, the protected RAM word intervals $[s, e)$ that `memory.read` weights
(`common/src/protected_words.rs::ProtectedWords::ranges`) and the admission check
`log K_ram ≥ 5`. Rust rejects a smaller exponent with `RamExponentTooSmall`
(`crates/binary-jolt-verifier/src/statement.rs:593-595`); the bound is the register count's
exponent, 5, for RV64I and for `RV64I_Zicclsm`
(`crates/binary-jolt-arith/src/configuration.rs:182-190`). -/
structure MemoryView where
  /-- The trace exponent and the chunk widths. -/
  layout : StageLayout
  /-- `log K_ram ≥ 5`: the register point `a_reg` is the top five coordinates of `a_ram`. -/
  ramFive : 5 ≤ layout.logKRam
  /-- The public rows of the program, with its RAM and I/O data.
  `crates/binary-jolt-verifier/src/public/bytecode.rs::packed_columns` (lines 33-83) -/
  pub : Tables.PublicRows layout.logKRam layout.logKBytecode
  /-- The protected RAM word intervals $[s, e)$. -/
  protectedWords : List (ℕ × ℕ)

namespace MemoryView

variable (V : MemoryView)

/-- `log_T`, the number of cycle bits. Rust bounds it by `LOG_T_MAX` in `TraceExponent::try_from`
(`crates/binary-jolt-arith/src/trace_exponent.rs:45-54`). -/
abbrev logT : ℕ := V.layout.logT

/-- The chunk widths of the bytecode index and of the RAM address. Rust: `Layout::bytecode_ra` and
`Layout::ram_ra` (`crates/binary-jolt-arith/src/layout.rs:670-680`). -/
abbrev widths : Layout.ChunkWidths := V.layout.widths

/-- `log_K_ram`, the sum of the RAM chunk widths.
`crates/binary-jolt-arith/src/layout.rs::Layout::log_K_ram` (lines 658-662) -/
abbrev logKRam : ℕ := V.layout.logKRam

/-- `log_K_bytecode`, the sum of the bytecode chunk widths.
`crates/binary-jolt-arith/src/layout.rs::Layout::log_K_bytecode` (lines 652-656) -/
abbrev logKBytecode : ℕ := V.layout.logKBytecode

/-- A Boolean trace of `2^{log_T}` rows of 256 columns. Rust: `SHEET_COLUMNS`
(`crates/binary-jolt-arith/src/layout.rs:12-13`). -/
abbrev BitTable : Type := V.layout.BitTable

attribute [coe] MemoryView.layout

/-- A memory view is read as its layout, so that the layout's dimensions apply to it. No Rust
counterpart: a coercion for the statements. -/
instance : CoeOut MemoryView StageLayout := ⟨MemoryView.layout⟩

end MemoryView

/-- **The memory view of an admitted `RV64I_Zicclsm` proof**: its layout, public rows and
protected words, with `log K_ram ≥ 5` from the admission check (`ZicclsmAdmitted.ramFive`). No Rust
counterpart: the part of the admitted statement that the memory stages read. -/
abbrev ZicclsmAdmitted.memoryView (adm : ZicclsmAdmitted) : MemoryView :=
  ⟨adm.layout, adm.ramFive, adm.pub, adm.protectedWords⟩

end BinaryJoltQed.Piop.Stages

namespace BinaryJoltQed.Verifier.Admitted

open BinaryJoltQed.Piop.Stages

/-- **The memory view of an admitted RV64I proof**: its layout, public rows and protected words,
with `log K_ram ≥ 5` from the admitted exponent range (`Admitted.dims`). No Rust counterpart: the
part of the admitted statement that the memory stages read. -/
@[coe] abbrev memoryView (adm : Admitted) : MemoryView :=
  ⟨adm.layout, adm.dims.ram.1, adm.pub, adm.protectedWords⟩

/-- An admitted RV64I proof is read as its memory view where a memory stage expects one. No Rust
counterpart: a coercion for the statements. -/
instance : CoeOut Admitted MemoryView := ⟨memoryView⟩

end BinaryJoltQed.Verifier.Admitted
