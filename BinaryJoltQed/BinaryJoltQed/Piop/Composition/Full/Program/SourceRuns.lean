import BinaryJoltQed.Piop.Composition.Full.Program.ImageLink
import BinaryJoltQed.Piop.Composition.Full.Program.Proofs.HaltInversion
import BinaryJoltQed.Piop.Composition.Full.Program.Proofs.RowsEncoded
import BinaryJoltQed.Spec.Full.Epoch1.Relation

/-!
# The committed-program theorem and what it still assumes

The full relation asks this of a committed key: every source that the committed table encodes
has a halting run with the declared outputs (`Spec.Full.Epoch1.ProgramRuns`). This module states
that theorem for `fullSet`, in every configuration (`fullSet_committed_programRuns`).

The proof splits what a source must give into two parts.

* Proved facts (`CommittedSourceFacts`). An encoded `fullSet` source gives all of them:
  `EncodesSource.sourceFacts`. They are the reading facts and codec identities of its rows, the
  alignment of its base part, its halt facts, and its image facts with the true image claim.
* Remaining premises, each a named `Prop` below. They are what the proof still assumes.
  * `ImageClaimChecked`: the image claim that an accepting run hands to `memory.value` is the
    true image claim of the table, at the one point where Rust checks it.
  * `ReplaysCommittedSource`: a source with the proved facts, and an accepting run that uses the
    true image claim, have a halting run.

What the accepting run is: a proposition `Accepts`. Read it as the identities that the full
verifier's soundness certifies on the message. The full verifier's composition is not yet
stated for committed keys, so `Accepts` stays abstract here.

## Main definitions

* `CommittedSourceFacts`: the proved facts of an encoded `fullSet` source.
* `ImageClaimChecked`, `ReplaysCommittedSource`: the remaining premises.

## Main statements

* `EncodesSource.sourceFacts`: an encoded `fullSet` source has the proved facts.
* `fullSet_committed_programRuns`: under the remaining premises, every encoded source runs.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full.Program

open BinaryJoltQed.Bytecode (Configuration)
open BinaryJoltQed.Verifier.Transcript (F128)
open BinaryJoltQed.Full (fullSet fullHaltSelector baseProgram)
open BinaryJoltQed.Protocol (lift)
open BinaryJoltQed.Protocol.EvalContext (mleAt)
open BinaryJoltQed.Protocol.Tables (PublicRows ofBool)
open BinaryJoltQed.Piop.Memory.Bytecode (committedHaltTerm)
open BinaryJoltQed.Piop.Memory.Image (ImagePoint imageClaimValue)
open BinaryJoltQed.Spec.Full.Epoch1 (ValidMetadata CommittedSource RecordTyping Frame AdviceShape
  AdviceBytes memoryOf noRows RunsTo ProgramRuns)

variable {cfg : Configuration}

/-! ### The proved facts -/

/-- **The proved facts of a committed `fullSet` source.** Let `table` be a committed table under
`key`, and `source` a source of `fullSet cfg`. The facts are those a public program gets from
admission, plus the image facts.

* `rows`: some public rows have the reading facts and satisfy the codec identities.
* `aligned`: the base part of the source is aligned.
* `halts`: if the halt term of a row is 1, the source lists the selected halt at its PC.
* `image`: the source's image words have the image facts of the table.
* `imageClaim`: the true image claim is the evaluation of the source's image words.

`crates/binary-jolt-verifier/src/key.rs:343` (`ProgramKey`) -/
structure CommittedSourceFacts (key : ValidMetadata cfg)
    (table : CommittedTable (StaticShape.ofKey key)) (source : CommittedSource (fullSet cfg)) :
    Prop where
  /-- Some public rows give the reading facts and satisfy the codec identities. -/
  rows : ∃ pub : PublicRows 0 key.logKBytecode, ReadsCommittedRows key table source.code pub ∧
    Protocol.Configured.RowsEncoded cfg key.lowestAddress.toBitVec pub
  /-- The base part of the source is aligned. -/
  aligned : Rv64i.Program.Aligned (baseProgram source.code)
  /-- A row whose halt term is 1 holds the selected halt at an aligned PC. -/
  halts : ∀ (panic : Bool) (finalPc : BitVec 64) (f : Fin (2 ^ key.logKBytecode)),
    key.pcBase.toNat + 4 * f.val = finalPc.toNat →
    committedHaltTerm cfg panic (fun c => ofBool (table .bytecode f c)) = 1 →
    finalPc.toNat % 4 = 0 ∧ source.code finalPc = some ((fullHaltSelector cfg).instr panic)
  /-- The source's image words have the image facts of the table. -/
  image : ReadsCommittedImage key table source.imageWord
  /-- The true image claim is the evaluation of the source's image words. -/
  imageClaim : ∀ (logKRam : ℕ) (fits : key.imageStart.toNat + 2 ^ key.logImageWords ≤ 2 ^ logKRam)
    (point : ImagePoint (committedImageShape key logKRam fits)),
    imageClaimValue (committedImageView key logKRam fits) point table =
      mleAt point.addressPoint fun k => lift (source.imageWord k.val) point.bitPoint

/-- **An encoded `fullSet` source has the proved facts.** Let `table` encode `source` under
`key`. Then `source` has every fact of `CommittedSourceFacts`, in every configuration.

Each fact comes from a proved result: `fullSet_committedRowsEncoded`,
`EncodesSource.baseProgram_aligned`, `fullSet_finalPcHalts`, `EncodesSource.readsImage` and
`ReadsCommittedImage.imageClaimValue_eq`. Why the encoding premise is there: the verifier never
checks that the table encodes a program.
`crates/binary-jolt-verifier/src/key.rs:343` (`ProgramKey`) -/
theorem EncodesSource.sourceFacts {key : ValidMetadata cfg}
    {table : CommittedTable (StaticShape.ofKey key)} {source : CommittedSource (fullSet cfg)}
    (enc : EncodesSource key table source) : CommittedSourceFacts key table source where
  rows := fullSet_committedRowsEncoded cfg key table source enc
  aligned := enc.baseProgram_aligned
  halts := fullSet_finalPcHalts cfg key table source enc
  image := enc.readsImage
  imageClaim _ _ point := enc.readsImage.imageClaimValue_eq (fun _ _ => rfl) point

/-! ### The remaining premises -/

/-- **The image claim of an accepting run is checked.** Let `memory.value` read the image claim
`imageInput.2` at the point `imageInput.1`. If the run accepts, that claim is the true image
claim of `table` at that point.

How to read the point: it is the final point of `memory.read`. Rust checks the image claim only
there. `checked_ram_initial_image` rejects any other point. The image batch takes the same point
as its input point. So the claim is asked for at one point, not at all points.

What would prove it: compose `committedImageBatch_round_by_round_sound` into the full verifier.
`crates/binary-jolt-verifier/src/stages/memory/image/verify.rs:47`
(`Output::checked_ram_initial_image`),
`crates/binary-jolt-verifier/src/stages/memory/value/verify.rs:94`
(`from_upstream_with_evaluators`) -/
def ImageClaimChecked (key : ValidMetadata cfg) (logKRam : ℕ)
    (fits : key.imageStart.toNat + 2 ^ key.logImageWords ≤ 2 ^ logKRam)
    (table : CommittedTable (StaticShape.ofKey key)) (Accepts : Prop)
    (imageInput : ImagePoint (committedImageShape key logKRam fits) × F128) : Prop :=
  Accepts →
    imageInput.2 = imageClaimValue (committedImageView key logKRam fits) imageInput.1 table

/-- **An accepting run replays a committed source.** Take a source, public rows with its reading
facts and codec identities, and its alignment and halt facts. Let the image claim at the point
`imageInput.1` be the evaluation of its image words there. If the run accepts, the source runs
`n` steps and halts as `header` says.

Why one point is enough: `memory.value` uses the image claim only at that point. Its soundness
there gives the initial RAM, up to its error, as for a public program.

What would prove it: extend `Epoch1.SheetExtraction.replay_of_identities` to `fullSet` steps and
to rows given by `ReadsCommittedRows`.
`crates/binary-jolt-verifier/src/verifier/entry.rs::verify` -/
def ReplaysCommittedSource (typing : RecordTyping (fullSet cfg)) (panic : Bool) {t : ℕ}
    (header : Spec.Epoch1.Header cfg t) (frame : Frame) (advice : Option AdviceShape)
    (bytes : AdviceBytes advice) (n : ℕ) (key : ValidMetadata cfg) (logKRam : ℕ)
    (fits : key.imageStart.toNat + 2 ^ key.logImageWords ≤ 2 ^ logKRam)
    (table : CommittedTable (StaticShape.ofKey key)) (Accepts : Prop)
    (imageInput : ImagePoint (committedImageShape key logKRam fits) × F128) : Prop :=
  ∀ (source : CommittedSource (fullSet cfg)) (pub : PublicRows 0 key.logKBytecode),
    ReadsCommittedRows key table source.code pub →
    Protocol.Configured.RowsEncoded cfg key.lowestAddress.toBitVec pub →
    Rv64i.Program.Aligned (baseProgram source.code) →
    (∀ (panic' : Bool) (finalPc : BitVec 64) (f : Fin (2 ^ key.logKBytecode)),
      key.pcBase.toNat + 4 * f.val = finalPc.toNat →
      committedHaltTerm cfg panic' (fun c => ofBool (table .bytecode f c)) = 1 →
      finalPc.toNat % 4 = 0 ∧ source.code finalPc = some ((fullHaltSelector cfg).instr panic')) →
    imageInput.2 = mleAt imageInput.1.addressPoint (fun k =>
      lift (source.imageWord k.val) imageInput.1.bitPoint) →
    Accepts →
    RunsTo (fullSet cfg) typing (fullHaltSelector cfg) panic header frame noRows
      (memoryOf advice source.imageWord bytes) source.code n

/-! ### The committed-program theorem -/

/-- **Every source a committed `fullSet` table encodes halts as declared.** Let an accepting run
hand the image claim `imageInput.2` to `memory.value` at the point `imageInput.1`. Assume the
two remaining premises. Then every source that `table` encodes under `key` runs `n` steps and
halts with the header's outputs.

How to read the Lean: the conclusion is the committed case of the full relation, `ProgramRuns`
at index `.committed key`. It unfolds to: every encoded source satisfies `RunsTo`.

Why each premise is there:
* `checked` ties the run's image claim to the table. The image batch proves it, up to its error.
* `replay` is the replay of the run's steps. It is not yet proved for committed programs.
* `accepts` is the accepting run.

Every other fact the replay needs is proved, by `EncodesSource.sourceFacts`.
`crates/binary-jolt-verifier/src/verifier/entry.rs::verify`,
`crates/binary-jolt-verifier/src/program.rs::Program` -/
theorem fullSet_committed_programRuns (typing : RecordTyping (fullSet cfg)) (panic : Bool)
    {t : ℕ} (header : Spec.Epoch1.Header cfg t) (frame : Frame) (advice : Option AdviceShape)
    (bytes : AdviceBytes advice) (n : ℕ) (key : ValidMetadata cfg) (logKRam : ℕ)
    (fits : key.imageStart.toNat + 2 ^ key.logImageWords ≤ 2 ^ logKRam)
    (table : CommittedTable (StaticShape.ofKey key)) (Accepts : Prop)
    (imageInput : ImagePoint (committedImageShape key logKRam fits) × F128)
    (checked : ImageClaimChecked key logKRam fits table Accepts imageInput)
    (replay : ReplaysCommittedSource typing panic header frame advice bytes n key logKRam fits
      table Accepts imageInput)
    (accepts : Accepts) :
    ProgramRuns (fullSet cfg) (committedOracle (fullSet cfg)) typing (fullHaltSelector cfg) panic
      header frame advice bytes n (.committed key) table := by
  intro source enc
  have facts : CommittedSourceFacts key table source := EncodesSource.sourceFacts enc
  obtain ⟨pub, reads, encoded⟩ := facts.rows
  exact replay source pub reads encoded facts.aligned facts.halts
    ((checked accepts).trans (facts.imageClaim logKRam fits imageInput.1)) accepts

end BinaryJoltQed.Piop.Composition.Full.Program
