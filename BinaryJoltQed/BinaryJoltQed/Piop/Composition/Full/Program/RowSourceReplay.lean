import BinaryJoltQed.Piop.Composition.Full.Program.FamilyReplay
import BinaryJoltQed.Run.Bridge.Program

/-!
# The base family's replay from the rows that the bytecode batch reads

The parity theorems hold only on plain shapes, which have a public program. The base family's
replay premise `FamilyReplayedOnAccept` is about a committed key. This module records where the
epoch-1 replay reads the public program, and restates the replay over an abstract source of rows.

## Where the epoch-1 replay reads the program

The replay is `Constraints.Run.Epoch1.replayAtSelected`. `SheetExtraction.replay_of_identities`
wraps it at an epoch-1 instance. It reads the program in three places, and nowhere else.

* The rows `b.pub` of the checked base `b`, reindexed to the selected widths. `EntryPc`,
  `FinalRowHalts`, `OutputsAgree`, `ProtectionHolds`, `LaneRowsHold` and `laneRow` read them.
  They are the rows at the fetched PCs.
* `listed : Spec.SourceProgram cfg b src`. Each listed instruction lowers to the valid row at its
  PC. Each valid row has a listed instruction. The code bytes at each listed PC decode to it.
* The admission facts of the rows: `RowsEncoded` and `PcRangeFits`, used through
  `selectedRowsOfFrame`.

The sheets and the record tables come from the message, not from the program. The checked base
holds a public `ConfiguredProgram`. That is why the epoch-1 instance, and so the parity theorems,
need a public program. The replay itself needs only the three facts above about some rows.

## The route

`ReadRowsLower` names the three facts for rows `pub`, a byte image and a program. A public program
has them from its table. A committed key has them from the encoding:
`EncodesSource.readRowsLower` proves it, with rows whose packed sheet is the bytecode face. So the
bytecode batch reads exactly those rows.

`BaseReplayFromReadRows` is the replay over such rows. It is stated, not proved. A proof is
`replayAtSelected` with its base rows and `listed` replaced by `ReadRowsLower`. That needs a
form of `replayAtSelected` whose program premises are those three facts. Today it takes a whole
`Spec.BaseAdmitted`, whose program is a public `ConfiguredProgram`.
`familyReplayedOnAccept_of_readRows` proves that this replay gives the base family's premise for a
committed key.

## Main definitions

* `ReadRowsLower`: the rows are the lowered rows of a program whose bytes decode to it.
* `BaseReplayFromReadRows`: the base family's steps replay a program whose rows the batch reads.

## Main statements

* `EncodesSource.readRowsLower`: an encoded source gives such rows.
* `familyReplayedOnAccept_of_readRows`: the replay over read rows gives `FamilyReplayedOnAccept`
  at the base member.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full.Program

open BinaryJoltQed.Bytecode (Configuration)
open BinaryJoltQed.Verifier.Transcript (F128)
open BinaryJoltQed.Full (InstructionSet fullSet)
open BinaryJoltQed.Full.InstructionSet (CodeAt)
open BinaryJoltQed.Protocol (lift)
open BinaryJoltQed.Protocol.EvalContext (mleAt)
open BinaryJoltQed.Protocol.Tables (PublicRows)
open BinaryJoltQed.Protocol.Configured (packedSheet)
open BinaryJoltQed.Piop.Memory.Image (ImagePoint)
open BinaryJoltQed.Spec.Full.Epoch1 (ValidMetadata CommittedSource Frame AdviceBytes Shape
  memoryOf)

/-! ### Rows that are the lowered rows of a program -/

/-- **The rows are the lowered rows of `code`, and the bytes decode to it.** Three facts, the
ones the epoch-1 replay reads from a public program.

* `program`: each listed instruction lowers to the valid row at its PC, each valid row has a
  listed instruction, and the bytes of `image` at each listed PC decode to the instruction.
* `encoded`: the rows satisfy the codec identities.
* `range`: the rows' PCs do not wrap.

Why the bytes: FENCE and `LUI x0, 0` lower to the same row. Only the bytes tell them apart.
`crates/binary-jolt-arith/src/bytecode/lower.rs::Bytecode::source_row` -/
structure ReadRowsLower (I : InstructionSet) (cfg : Configuration) (lowestAddress : UInt64)
    {b : ℕ} (pub : PublicRows 0 b) (image : ℕ → Option (BitVec 8)) (code : I.Program) :
    Prop where
  /-- The rows are the lowered rows of `code`, and the bytes decode to it. -/
  program : Spec.Full.Epoch1.SourceProgram I cfg lowestAddress pub image code
  /-- The rows satisfy the codec identities. -/
  encoded : Protocol.Configured.RowsEncoded cfg lowestAddress.toBitVec pub
  /-- The rows' PCs do not wrap. -/
  range : pub.PcRangeFits

variable {cfg : Configuration}

/-- **An encoded source gives rows that the bytecode batch reads.** Let `table` encode `source`
under `key`. Let the bytes of `image` at each listed PC decode to the source's instruction. Then
some rows have the bytecode face as packed sheet, and they are the lowered rows of the source.

Why `codeBytes` is a premise: the byte image is the frame's initial RAM, which the key alone does
not fix. `EncodesSource.codeAt_ramImage` proves it at the frame's image, under the instance's
layout facts.
`crates/binary-jolt-verifier/src/key.rs:343` (`ProgramKey`) -/
theorem EncodesSource.readRowsLower {key : ValidMetadata cfg}
    {table : CommittedTable (StaticShape.ofKey key)} {source : CommittedSource (fullSet cfg)}
    (enc : EncodesSource key table source) {image : ℕ → Option (BitVec 8)}
    (codeBytes : ∀ pc i, source.code pc = some i → CodeAt image pc i) :
    ∃ pub : PublicRows 0 key.logKBytecode,
      (∀ k y, table .bytecode k y = packedSheet cfg key.lowestAddress.toBitVec pub k y) ∧
        ReadRowsLower (fullSet cfg) cfg key.lowestAddress pub image source.code := by
  obtain ⟨pub, reads, encoded⟩ := enc.sourceFacts.rows
  refine ⟨pub, reads.sheet, ⟨⟨fun pc i listed => ?_, fun pc k atPc valid => ?_, codeBytes⟩,
    encoded, reads.range⟩⟩
  · obtain ⟨k, row, hpc, lowered, stored⟩ := reads.lowers.covers pc i listed
    exact ⟨k, row, hpc ▸ BinaryJoltQed.Run.rowIndex_pc reads.range k, lowered, stored⟩
  · obtain ⟨i, -, hcode, -, -⟩ := reads.lowers.lists k valid
    rw [← BinaryJoltQed.Run.pc_of_rowIndex reads.range atPc, hcode]
    rfl

/-! ### The replay over read rows -/

variable {s : Shape}

/-- **The base family's steps replay a program whose rows the bytecode batch reads.** Take a
source and rows `pub` whose packed sheet is the bytecode face of `table`. Let the rows be the
lowered rows of the source, with the bytes of the run's initial RAM. Let the image claim that
`memory.value` receives be the source's image evaluation. If the run accepts, the decoded run
executes the source's base steps correctly (`FamilyStepsFollowed` at the base member).

The premises on the program are only those the epoch-1 replay reads: the rows at the fetched
PCs and the facts of `ReadRowsLower`. For a public program the public table supplies them.
For a committed key `EncodesSource.readRowsLower` does.

This is a statement, not yet a theorem. See the module docstring for the missing step.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs:249`
(`verify_hosting_with_rounds`), `crates/binary-jolt-trace/src/adapt.rs:119` (`adapt`) -/
def BaseReplayFromReadRows (frame : Frame) (bytes : AdviceBytes s.adviceRegion) (run : RunView s)
    (key : ValidMetadata s.configuration) (logKRam : ℕ)
    (fits : key.imageStart.toNat + 2 ^ key.logImageWords ≤ 2 ^ logKRam)
    (table : CommittedTable (StaticShape.ofKey key)) (Accepts : Prop)
    (imageInput : ImagePoint (committedImageShape key logKRam fits) × F128) : Prop :=
  ∀ (source : CommittedSource (fullSet s.configuration)) (pub : PublicRows 0 key.logKBytecode),
    (∀ k y, table .bytecode k y =
      packedSheet s.configuration key.lowestAddress.toBitVec pub k y) →
    ReadRowsLower (fullSet s.configuration) s.configuration key.lowestAddress pub
      (frame.ramImage (memoryOf s.adviceRegion source.imageWord bytes)) source.code →
    imageInput.2 = mleAt imageInput.1.addressPoint (fun k =>
      lift (source.imageWord k.val) imageInput.1.bitPoint) →
    Accepts →
    FamilyStepsFollowed ⟨.base, rfl⟩ frame source.code run

/-- **The replay over read rows gives the base family's premise for a committed key.** Let the
bytes of each encoded source decode at the frame's initial RAM. Then `BaseReplayFromReadRows`
gives `FamilyReplayedOnAccept` at the base member.

Why `codeBytes` is a premise: `EncodesSource.codeAt_ramImage` proves it, under the instance's
layout facts, which this statement does not carry.
`crates/binary-jolt-verifier/src/verifier/entry.rs:136` (`verify`) -/
theorem familyReplayedOnAccept_of_readRows {frame : Frame} {bytes : AdviceBytes s.adviceRegion}
    {run : RunView s} {key : ValidMetadata s.configuration} {logKRam : ℕ}
    {fits : key.imageStart.toNat + 2 ^ key.logImageWords ≤ 2 ^ logKRam}
    {table : CommittedTable (StaticShape.ofKey key)} {Accepts : Prop}
    {imageInput : ImagePoint (committedImageShape key logKRam fits) × F128}
    (codeBytes : ∀ source : CommittedSource (fullSet s.configuration),
      EncodesSource key table source → ∀ pc i, source.code pc = some i →
        CodeAt (frame.ramImage (memoryOf s.adviceRegion source.imageWord bytes)) pc i)
    (replay : BaseReplayFromReadRows frame bytes run key logKRam fits table Accepts imageInput) :
    FamilyReplayedOnAccept ⟨.base, rfl⟩ frame run key logKRam fits table Accepts imageInput := by
  intro source facts accepts
  obtain ⟨pub, sheet, rows⟩ := facts.1.readRowsLower (codeBytes source facts.1)
  exact replay source pub sheet rows facts.2 accepts

end BinaryJoltQed.Piop.Composition.Full.Program
