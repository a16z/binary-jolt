import BinaryJoltQed.Piop.Composition.Full.Program.SourceRuns
import BinaryJoltQed.Piop.Composition.Full.Proofs.DecodedRun

/-!
# The decoded run follows every committed source

`fullSet_committed_programRuns` concludes `ProgramRuns` for a committed key. That asks each
encoded source for some halting run of its own. The extraction statement asks more. Through
`DecodeRunAgrees` it asks that one run, the decoded run, follows every encoded source fetch for
fetch (`SourcesFollowed`).

`ProgramRuns` does not give that. It gives each source its own states, and it says nothing of
the instruction that the decoded program lists. So the replay premise here names the run.
`ReplaysCommittedSourceAlong` concludes `RunFollows` for the given run, not `RunsTo`. It implies
`ReplaysCommittedSource` at the run's length (`ReplaysCommittedSourceAlong.replays`).

With that premise, the premises of `fullSet_committed_programRuns` give the committed half of
`SourcesFollowed`. With the public half as a premise, they give `DecodeRunAgrees`, and so
`FullRelation` at `semanticInstance x.1 x.2`.

## Main definitions

* `CommittedReplayFacts`: the proved facts of a source, with the image claim that the run uses.
* `ReplaysCommittedSourceAlong`: the replay premise, along a given run.
* `SourcePremises`: what the run needs at each program index.

## Main statements

* `fullSet_committed_sourcesFollowed`: the committed half of `SourcesFollowed`.
* `decodeRunAgrees_of_sourcePremises`, `fullRelation_of_sourcePremises`: the link to the
  extraction statement.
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
open BinaryJoltQed.Piop.Memory.Image (ImagePoint)
open BinaryJoltQed.Spec.Full.Epoch1 (ValidMetadata CommittedSource RecordTyping Frame AdviceBytes
  Shape ProgramIndex ProgramData memoryOf noRows)

/-! ### The replay premise along a given run -/

/-- **The facts that the replay of a committed source may use.** Let `pub` be public rows,
`source` a source of `fullSet cfg`. Let `memory.value` read the image claim `imageInput.2` at the
point `imageInput.1`. The facts are five.

* The rows give the reading facts of `table` and satisfy the codec identities.
* The base part of the source is aligned.
* A row whose halt term is 1 holds the selected halt at an aligned PC.
* The claim is the evaluation of the source's image words at that point.

These are the premises of `ReplaysCommittedSource`, gathered in one conjunction.
`crates/binary-jolt-verifier/src/key.rs:343` (`ProgramKey`) -/
def CommittedReplayFacts {cfg : Configuration} (key : ValidMetadata cfg) (logKRam : ℕ)
    (fits : key.imageStart.toNat + 2 ^ key.logImageWords ≤ 2 ^ logKRam)
    (table : CommittedTable (StaticShape.ofKey key))
    (imageInput : ImagePoint (committedImageShape key logKRam fits) × F128)
    (source : CommittedSource (fullSet cfg)) (pub : PublicRows 0 key.logKBytecode) : Prop :=
  ReadsCommittedRows key table source.code pub ∧
    Protocol.Configured.RowsEncoded cfg key.lowestAddress.toBitVec pub ∧
    Rv64i.Program.Aligned (baseProgram source.code) ∧
    (∀ (panic' : Bool) (finalPc : BitVec 64) (f : Fin (2 ^ key.logKBytecode)),
      key.pcBase.toNat + 4 * f.val = finalPc.toNat →
      committedHaltTerm cfg panic' (fun c => ofBool (table .bytecode f c)) = 1 →
      finalPc.toNat % 4 = 0 ∧ source.code finalPc = some ((fullHaltSelector cfg).instr panic')) ∧
    imageInput.2 = mleAt imageInput.1.addressPoint fun k =>
      lift (source.imageWord k.val) imageInput.1.bitPoint

variable {s : Shape}

/-- **An accepting run replays each committed source along the decoded run.** Take a source and
public rows with the facts of `CommittedReplayFacts`. If the run accepts, the decoded run `run`
follows the source: `RunFollows`. That is, the run's states are a halting run of the source from
its image and the advice, and at each state the decoded program fetches the source's instruction.

Why the run is given: the extraction statement reads one decoded run for every source.
`ReplaysCommittedSource` lets each source pick its own states, which is weaker.
`crates/binary-jolt-trace/src/adapt.rs:72` (`Execution`) -/
def ReplaysCommittedSourceAlong (typing : RecordTyping (fullSet s.configuration)) (panic : Bool)
    {t : ℕ} (header : Spec.Epoch1.Header s.configuration t) (frame : Frame)
    (bytes : AdviceBytes s.adviceRegion) (run : RunView s) (key : ValidMetadata s.configuration)
    (logKRam : ℕ) (fits : key.imageStart.toNat + 2 ^ key.logImageWords ≤ 2 ^ logKRam)
    (table : CommittedTable (StaticShape.ofKey key)) (Accepts : Prop)
    (imageInput : ImagePoint (committedImageShape key logKRam fits) × F128) : Prop :=
  ∀ (source : CommittedSource (fullSet s.configuration)) (pub : PublicRows 0 key.logKBytecode),
    CommittedReplayFacts key logKRam fits table imageInput source pub → Accepts →
    RunFollows typing (fullHaltSelector s.configuration) panic header frame noRows
      (memoryOf s.adviceRegion source.imageWord bytes) source.code run

section Along

variable {typing : RecordTyping (fullSet s.configuration)} {panic : Bool} {t : ℕ}
  {header : Spec.Epoch1.Header s.configuration t} {frame : Frame}
  {bytes : AdviceBytes s.adviceRegion} {run : RunView s} {key : ValidMetadata s.configuration}
  {logKRam : ℕ} {fits : key.imageStart.toNat + 2 ^ key.logImageWords ≤ 2 ^ logKRam}
  {table : CommittedTable (StaticShape.ofKey key)} {Accepts : Prop}
  {imageInput : ImagePoint (committedImageShape key logKRam fits) × F128}

/-- **The replay along a run gives the replay premise of `fullSet_committed_programRuns`,** at
the run's length. A followed run is a halting run of the source (`RunFollows.runsTo`). -/
theorem ReplaysCommittedSourceAlong.replays
    (h : ReplaysCommittedSourceAlong typing panic header frame bytes run key logKRam fits table
      Accepts imageInput) :
    ReplaysCommittedSource typing panic header frame s.adviceRegion bytes run.length key logKRam
      fits table Accepts imageInput :=
  fun source pub reads encoded aligned halts imageClaim accepts =>
    (h source pub ⟨reads, encoded, aligned, halts, imageClaim⟩ accepts).runsTo

/-- **The decoded run follows every source that a committed table encodes.** This is the
committed half of `SourcesFollowed`.

Its premises are those of `fullSet_committed_programRuns`, with the replay along the run.

* `checked` ties the run's image claim to the table.
* `along` replays each source along the decoded run.
* `accepts` is the accepting run.

Every other fact comes from `EncodesSource.sourceFacts`.
`crates/binary-jolt-verifier/src/verifier/entry.rs:136` (`verify`) -/
theorem fullSet_committed_sourcesFollowed
    (checked : ImageClaimChecked key logKRam fits table Accepts imageInput)
    (along : ReplaysCommittedSourceAlong typing panic header frame bytes run key logKRam fits
      table Accepts imageInput)
    (accepts : Accepts) :
    SourcesFollowed typing (fullHaltSelector s.configuration) panic header frame bytes run
      (.committed key) table := by
  intro source enc
  have facts : CommittedSourceFacts key table source := EncodesSource.sourceFacts enc
  obtain ⟨pub, reads, encoded⟩ := facts.rows
  exact along source pub ⟨reads, encoded, facts.aligned, facts.halts,
    (checked accepts).trans (facts.imageClaim logKRam fits imageInput.1)⟩ accepts

end Along

/-! ### The link to the extraction statement -/

/-- **What the decoded run needs at each program index.**

* A public program: the decoded run follows it. This half is not this module's subject, so it
  stays as stated in `SourcesFollowed`.
* A committed key: for some RAM size that fits the key's image, the run's image claim
  `imageInputOf key logKRam fits` is checked, and each encoded source is replayed along the run.

Read `imageInputOf` as the point where the run's `memory.value` reads the image claim, with that
claim, for each key and RAM size. It is fixed by the run, not chosen here.
`crates/binary-jolt-verifier/src/program.rs::Program` -/
def SourcePremises (typing : RecordTyping (fullSet s.configuration)) (panic : Bool) {t : ℕ}
    (header : Spec.Epoch1.Header s.configuration t) (frame : Frame)
    (bytes : AdviceBytes s.adviceRegion) (run : RunView s) (Accepts : Prop)
    (imageInputOf : (key : ValidMetadata s.configuration) → (logKRam : ℕ) →
      (fits : key.imageStart.toNat + 2 ^ key.logImageWords ≤ 2 ^ logKRam) →
      ImagePoint (committedImageShape key logKRam fits) × F128) :
    (index : ProgramIndex s.configuration) →
      ProgramData (fullSet s.configuration) (committedOracle (fullSet s.configuration))
        s.configuration frame index → Prop
  | .publicProgram, program =>
    SourcesFollowed typing (fullHaltSelector s.configuration) panic header frame bytes run
      .publicProgram program
  | .committed key, table =>
    ∃ (logKRam : ℕ) (fits : key.imageStart.toNat + 2 ^ key.logImageWords ≤ 2 ^ logKRam),
      ImageClaimChecked key logKRam fits table Accepts (imageInputOf key logKRam fits) ∧
        ReplaysCommittedSourceAlong typing panic header frame bytes run key logKRam fits table
          Accepts (imageInputOf key logKRam fits)

/-- **The premises at an index give `SourcesFollowed` there,** once the run accepts. The
committed case is `fullSet_committed_sourcesFollowed`. -/
theorem SourcePremises.sourcesFollowed {typing : RecordTyping (fullSet s.configuration)}
    {panic : Bool} {t : ℕ} {header : Spec.Epoch1.Header s.configuration t} {frame : Frame}
    {bytes : AdviceBytes s.adviceRegion} {run : RunView s} {Accepts : Prop}
    {imageInputOf : (key : ValidMetadata s.configuration) → (logKRam : ℕ) →
      (fits : key.imageStart.toNat + 2 ^ key.logImageWords ≤ 2 ^ logKRam) →
      ImagePoint (committedImageShape key logKRam fits) × F128} :
    {index : ProgramIndex s.configuration} →
      {program : ProgramData (fullSet s.configuration) (committedOracle (fullSet s.configuration))
        s.configuration frame index} →
      SourcePremises typing panic header frame bytes run Accepts imageInputOf index program →
      Accepts →
      SourcesFollowed typing (fullHaltSelector s.configuration) panic header frame bytes run
        index program
  | .publicProgram, _, h, _ => h
  | .committed _, _, ⟨_, _, checked, along⟩, accepts =>
    fullSet_committed_sourcesFollowed checked along accepts

section Extraction

variable {typing : ∀ configuration, RecordTyping (fullSet configuration)}
  {replay : Replay typing s}
  {decodeRun : BitTableInstance s → (committedBundle s).Data → RunView s}

/-- **The source premises give `DecodeRunAgrees`.** Take a statement, input oracle data and a
message that satisfy the identities of `replay`. Let the decoded run have the extracted length
and satisfy `SourcePremises` at the semantic instance's program. Then `decodeRun` agrees with
`replay`.

Why `Accepts` is the identities here: the identities are what the verifier certifies on an
accepting run. `imageInputOf x message` is the point and image claim that this run hands to
`memory.value`.
`crates/binary-jolt-verifier/src/verifier/entry.rs:136` (`verify`) -/
theorem decodeRunAgrees_of_sourcePremises
    (imageInputOf : PublicStatement s × (programBundle s).Data → WitnessMessage s →
      (key : ValidMetadata s.configuration) → (logKRam : ℕ) →
      (fits : key.imageStart.toNat + 2 ^ key.logImageWords ≤ 2 ^ logKRam) →
      ImagePoint (committedImageShape key logKRam fits) × F128)
    (premises : ∀ x message, replay.Identities x message →
      (decodeRun (semanticInstance x.1 x.2) (x.2, message)).length = replay.steps x message.1 ∧
        SourcePremises (typing s.configuration) x.1.frame.panic (s.headerAt x.1.frame.finalPc)
          x.1.frame (adviceBytesOf s.adviceRegion message.2)
          (decodeRun (semanticInstance x.1 x.2) (x.2, message)) (replay.Identities x message)
          (imageInputOf x message) s.index (semanticInstance x.1 x.2).program) :
    DecodeRunAgrees replay decodeRun := fun x message identities =>
  ⟨(premises x message identities).1, (premises x message identities).2.sourcesFollowed identities⟩

/-- **The source premises give the full relation.** Under the premises of
`decodeRunAgrees_of_sourcePremises`, the extracted witness is a witness of `FullRelation` at
`semanticInstance x.1 x.2`. This is `DecodeRunAgrees.fullRelation`.
`crates/binary-jolt-verifier/src/verifier/entry.rs:136` (`verify`) -/
theorem fullRelation_of_sourcePremises
    (imageInputOf : PublicStatement s × (programBundle s).Data → WitnessMessage s →
      (key : ValidMetadata s.configuration) → (logKRam : ℕ) →
      (fits : key.imageStart.toNat + 2 ^ key.logImageWords ≤ 2 ^ logKRam) →
      ImagePoint (committedImageShape key logKRam fits) × F128)
    (premises : ∀ x message, replay.Identities x message →
      (decodeRun (semanticInstance x.1 x.2) (x.2, message)).length = replay.steps x message.1 ∧
        SourcePremises (typing s.configuration) x.1.frame.panic (s.headerAt x.1.frame.finalPc)
          x.1.frame (adviceBytesOf s.adviceRegion message.2)
          (decodeRun (semanticInstance x.1 x.2) (x.2, message)) (replay.Identities x message)
          (imageInputOf x message) s.index (semanticInstance x.1 x.2).program)
    (x : PublicStatement s × (programBundle s).Data) (message : WitnessMessage s)
    (identities : replay.Identities x message) :
    FullRelation typing s x (extractWith replay.steps x message) :=
  (decodeRunAgrees_of_sourcePremises imageInputOf premises).fullRelation x message identities

end Extraction

end BinaryJoltQed.Piop.Composition.Full.Program
