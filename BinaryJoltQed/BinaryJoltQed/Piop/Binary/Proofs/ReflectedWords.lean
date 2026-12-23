import BinaryJoltQed.Piop.Binary.Defs.ReflectedWords
import BinaryJoltQed.Piop.Binary.Proofs.CoreTable

/-!
# The reflected high words hold bits

The reflected high words of `Defs/ReflectedWords.lean` are sums of products of fetched public
bits, register selectors and register history. A ring hom commutes with each of them, so over
$\mathbb{F}_{2^{128}}$ they are images of the same words over $\mathbb{F}_2$, hence bits. This
closes `TraceSources.ReflectedBoolean` for `TraceSources.ofCore`. With it, the base view of a
core table meets `BinaryView.SourcesBoolean` as soon as every committed cell is a bit.

## Main statements

* `pairTag_map`, `reflectedSelector_map`, `reflectedRead_map`: the tables commute with a ring
  hom.
* `reflectedRead_isBit`: on a Boolean trace, each reflected bit is a bit.
* `TraceSources.ofCore_reflectedBoolean`: the reflected words of `ofCore` hold bits.
* `TraceSources.ofCore_sourcesBoolean`: the base view of a core table with Boolean cells meets
  `SourcesBoolean`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Binary

open Interactive Verifier Verifier.Transcript
open Reduce.Cycles (TableView)
open Protocol.Tables (PublicRows logKRam logKBytecode IsBit mapTable ofBool bitHom)

section Map

variable {R S : Type*} [CommRing R] [CommRing S] (φ : R →+* S) {T : ℕ}
  (cfg : Bytecode.Configuration) (widths : Protocol.Layout.ChunkWidths)
  (bits : Fin T → Fin 256 → R) (pub : PublicRows (logKRam widths) (logKBytecode widths))

/-- The pair tag commutes with a ring hom. -/
theorem pairTag_map (j : Fin T) :
    pairTag cfg widths (mapTable φ bits) pub j = φ (pairTag cfg widths bits pub j) := by
  rw [pairTag, pairTag, ← Protocol.Tables.fetch_map]
  simp only [Protocol.Tables.map_ofBool]

/-- The paired register selectors commute with a ring hom. -/
theorem reflectedSelector_map (r : Fin 3) (u : Fin 32) (j : Fin T) :
    reflectedSelector widths (mapTable φ bits) pub r u j =
      φ (reflectedSelector widths bits pub r u j) := by
  fin_cases r
  · exact Protocol.Tables.rs1Ra_map φ widths bits pub _ j
  · exact Protocol.Tables.rs2Ra_map φ widths bits pub _ j
  · exact Protocol.Tables.rdWa_map φ widths bits pub _ j

/-- The reflected high words commute with a ring hom. -/
theorem reflectedRead_map (r : Fin 3) (i : Fin 64) (j : Fin T) :
    reflectedRead cfg widths (mapTable φ bits) pub r i j =
      φ (reflectedRead cfg widths bits pub r i j) := by
  simp only [reflectedRead, map_sum, map_mul, reflectedSelector_map, pairTag_map,
    Protocol.Tables.regVal_map]

end Map

/-- **Each reflected bit is a bit on a Boolean trace.** Over a field of characteristic two, the
reflected high words of a trace of bits take only the values 0 and 1.

Why it holds: the words are the image of the same words over $\mathbb{F}_2$
(`reflectedRead_map`), and every element of $\mathbb{F}_2$ maps to 0 or 1. -/
theorem reflectedRead_isBit {F : Type*} [Field F] [CharP F 2] {T : ℕ}
    (boolBits : Fin T → Fin 256 → Bool) (cfg : Bytecode.Configuration)
    (widths : Protocol.Layout.ChunkWidths) (pub : PublicRows (logKRam widths) (logKBytecode widths))
    (r : Fin 3) (i : Fin 64) (j : Fin T) :
    IsBit (reflectedRead cfg widths (fun j y => (ofBool (boolBits j y) : F)) pub r i j) := by
  rw [Protocol.Tables.embed_eq_mapTable, reflectedRead_map]
  exact Protocol.Tables.isBit_bitHom _

namespace TraceSources

variable {admitted : Admitted} {O : OracleBundle} (core : TableView admitted O)
  (bytecode : Memory.Bytecode.NativeConfiguration admitted)

/-- **The reflected words of a core table hold bits when sheet zero does.**

Why the premise: `hTrace` says each trace cell is a bit. The reflected words are then bits by
`reflectedRead_isBit`. -/
theorem ofCore_reflectedBoolean {data : O.Data}
    (hTrace : (ofCore core bytecode).TraceBoolean data) :
    (ofCore core bytecode).ReflectedBoolean data := by
  intro r i j
  change IsBit (reflectedRead bytecode.configuration admitted.widths
    ((ofCore core bytecode).bits data) bytecode.pub r i j)
  rw [bits_eq_ofBool _ hTrace]
  exact reflectedRead_isBit _ _ _ _ r i j

/-- **The base view of a core table meets `SourcesBoolean` when every cell is a bit.** At every
cycle, each word source that a binary product gathers holds a 64-bit word, and `ADVICE` holds a
selector. The reflected high words are Rust's, not an input.

Why the premise: `hCells` says every committed cell is a bit. The epoch-1 tables meet it with
no premise (`Composition.traceView_cellsBoolean`, `Epoch1.Original.table_cellsBoolean`). The full
host meets it under `HostTableBoolean`.
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs:248` (`SourceId::shape`) -/
theorem ofCore_sourcesBoolean {data : O.Data} (hCells : core.CellsBoolean data) :
    (BinaryView.ofTrace (ofCore core bytecode)).SourcesBoolean data :=
  have hTrace := traceBoolean_of_cellsBoolean (ofCore core bytecode) hCells
  sourcesBoolean _ hTrace (ofCore_reflectedBoolean core bytecode hTrace)

end TraceSources

end BinaryJoltQed.Piop.Binary
