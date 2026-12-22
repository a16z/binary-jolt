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
`SourcesFollowed`. With the public half as a premise, they give `FullRelation` at
`semanticInstance x.1 x.2` on every message with the identities. From that the module builds the
`Replay` (`replayOfSourcePremises`), and the decoded run agrees with it (`DecodeRunAgrees`).

## Main definitions

* `CommittedReplayFacts`: the encoding of a source, with the image claim that the run uses.
* `ReplaysCommittedSourceAlong`: the replay premise, along a given run.
* `SourcePremises`: what the run needs at each program index.
* `ExtractionPremises`: the length and `SourcePremises` on each message with the identities.

## Main statements

* `fullSet_committed_sourcesFollowed`: the committed half of `SourcesFollowed`.
* `fullRelation_of_sourcePremises`: the extraction premises give the full relation, with no
  `Replay` given in advance.
* `replayOfSourcePremises`, `decodeRunAgrees_of_sourcePremises`: the replay those premises build,
  and the decoded run's agreement with it.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full.Program

open BinaryJoltQed.Bytecode (Configuration)
open BinaryJoltQed.Verifier.Transcript (F128)
open BinaryJoltQed.Full (fullSet fullHaltSelector)
open BinaryJoltQed.Protocol (lift)
open BinaryJoltQed.Protocol.EvalContext (mleAt)
open BinaryJoltQed.Piop.Memory.Image (ImagePoint)
open BinaryJoltQed.Spec.Full.Epoch1 (ValidMetadata CommittedSource RecordTyping Frame AdviceBytes
  Shape ProgramIndex ProgramData memoryOf noRows)

/-! ### The replay premise along a given run -/

/-- **What the replay of a committed source receives.** Let `source` be a source of `fullSet cfg`.
Let `memory.value` read the image claim `imageInput.2` at the point `imageInput.1`. Two facts hold.

* `table` encodes `source` under `key` (`EncodesSource`).
* The claim is the evaluation of the source's image words at that point.

Why the encoding, not the row facts: FENCE and `LUI x0, 0` lower to the same row. Rows alone
cannot fix which of the two a fetched PC lists. The row, alignment, halt and image facts follow
from the encoding: `CommittedReplayFacts.sourceFacts`.
`crates/binary-jolt-verifier/src/key.rs:343` (`ProgramKey`) -/
def CommittedReplayFacts {cfg : Configuration} (key : ValidMetadata cfg) (logKRam : ℕ)
    (fits : key.imageStart.toNat + 2 ^ key.logImageWords ≤ 2 ^ logKRam)
    (table : CommittedTable (StaticShape.ofKey key))
    (imageInput : ImagePoint (committedImageShape key logKRam fits) × F128)
    (source : CommittedSource (fullSet cfg)) : Prop :=
  EncodesSource key table source ∧
    imageInput.2 = mleAt imageInput.1.addressPoint fun k =>
      lift (source.imageWord k.val) imageInput.1.bitPoint

/-- **The replay's evidence gives the proved facts of the source:** its rows, alignment, halt and
image facts (`EncodesSource.sourceFacts`). -/
theorem CommittedReplayFacts.sourceFacts {cfg : Configuration} {key : ValidMetadata cfg}
    {logKRam : ℕ} {fits : key.imageStart.toNat + 2 ^ key.logImageWords ≤ 2 ^ logKRam}
    {table : CommittedTable (StaticShape.ofKey key)}
    {imageInput : ImagePoint (committedImageShape key logKRam fits) × F128}
    {source : CommittedSource (fullSet cfg)}
    (h : CommittedReplayFacts key logKRam fits table imageInput source) :
    CommittedSourceFacts key table source :=
  h.1.sourceFacts

variable {s : Shape}

/-- **An accepting run replays each committed source along the decoded run.** Take a source with
the evidence of `CommittedReplayFacts`. If the run accepts, the decoded run `run`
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
  ∀ source : CommittedSource (fullSet s.configuration),
    CommittedReplayFacts key logKRam fits table imageInput source → Accepts →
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
  fun source enc imageClaim accepts => (h source ⟨enc, imageClaim⟩ accepts).runsTo

/-- **The decoded run follows every source that a committed table encodes.** This is the
committed half of `SourcesFollowed`.

Its premises are those of `fullSet_committed_programRuns`, with the replay along the run.

* `checked` is the truth obligation of the image claim that the prover reports.
* `along` replays each source along the decoded run, with the claim that `memory.value` receives.
* `accepts` is the accepting run.

The replay receives the encoding itself, and the image claim from `checked`.
`crates/binary-jolt-verifier/src/verifier/entry.rs:136` (`verify`) -/
theorem fullSet_committed_sourcesFollowed {handoff : ImageHandoff key logKRam fits}
    (checked : ImageClaimChecked key logKRam fits table Accepts handoff)
    (along : ReplaysCommittedSourceAlong typing panic header frame bytes run key logKRam fits
      table Accepts handoff.valueInput)
    (accepts : Accepts) :
    SourcesFollowed typing (fullHaltSelector s.configuration) panic header frame bytes run
      (.committed key) table :=
  fun source enc => along source ⟨enc, checked.valueClaim_eq enc accepts⟩ accepts

end Along

/-! ### The link to the extraction statement -/

/-- **What the decoded run needs at each program index.**

* A public program: the decoded run follows it. This half is not this module's subject, so it
  stays as stated in `SourcesFollowed`.
* A committed key: the key's image fits the frame's RAM. The reported image claim meets its truth
  obligation, and each encoded source is replayed along the run with the claim that
  `memory.value` receives.

The RAM size is the frame's, $2^{\mathtt{logKRam}}$ words for the frame's chunk widths. It is not
chosen here. Read `handoffOf key fits` as the image stage's data in this run: the final point of
`memory.read`, the reported scalar and the image output (`ImageHandoff`).
`crates/binary-jolt-verifier/src/program.rs::Program` -/
def SourcePremises (typing : RecordTyping (fullSet s.configuration)) (panic : Bool) {t : ℕ}
    (header : Spec.Epoch1.Header s.configuration t) (frame : Frame)
    (bytes : AdviceBytes s.adviceRegion) (run : RunView s) (Accepts : Prop)
    (handoffOf : (key : ValidMetadata s.configuration) →
      (fits : key.imageStart.toNat + 2 ^ key.logImageWords ≤
        2 ^ Protocol.Tables.logKRam frame.widths) →
      ImageHandoff key (Protocol.Tables.logKRam frame.widths) fits) :
    (index : ProgramIndex s.configuration) →
      ProgramData (fullSet s.configuration) (committedOracle (fullSet s.configuration))
        s.configuration frame index → Prop
  | .publicProgram, program =>
    SourcesFollowed typing (fullHaltSelector s.configuration) panic header frame bytes run
      .publicProgram program
  | .committed key, table =>
    ∃ fits : key.imageStart.toNat + 2 ^ key.logImageWords ≤
        2 ^ Protocol.Tables.logKRam frame.widths,
      ImageClaimChecked key _ fits table Accepts (handoffOf key fits) ∧
        ReplaysCommittedSourceAlong typing panic header frame bytes run key _ fits table Accepts
          (handoffOf key fits).valueInput

/-- **The premises at an index give `SourcesFollowed` there,** once the run accepts. The
committed case is `fullSet_committed_sourcesFollowed`. -/
theorem SourcePremises.sourcesFollowed {typing : RecordTyping (fullSet s.configuration)}
    {panic : Bool} {t : ℕ} {header : Spec.Epoch1.Header s.configuration t} {frame : Frame}
    {bytes : AdviceBytes s.adviceRegion} {run : RunView s} {Accepts : Prop}
    {handoffOf : (key : ValidMetadata s.configuration) →
      (fits : key.imageStart.toNat + 2 ^ key.logImageWords ≤
        2 ^ Protocol.Tables.logKRam frame.widths) →
      ImageHandoff key (Protocol.Tables.logKRam frame.widths) fits} :
    {index : ProgramIndex s.configuration} →
      {program : ProgramData (fullSet s.configuration) (committedOracle (fullSet s.configuration))
        s.configuration frame index} →
      SourcePremises typing panic header frame bytes run Accepts handoffOf index program →
      Accepts →
      SourcesFollowed typing (fullHaltSelector s.configuration) panic header frame bytes run
        index program
  | .publicProgram, _, h, _ => h
  | .committed _, _, ⟨_, checked, along⟩, accepts =>
    fullSet_committed_sourcesFollowed checked along accepts

section Extraction

variable {typing : ∀ configuration, RecordTyping (fullSet configuration)}
  {decodeRun : BitTableInstance s → (committedBundle s).Data → RunView s}

/-- **What the decoded run needs on each message that satisfies the identities.** Take
identities `Identities` on the statement, the input oracle's data and the message, and a step
count `steps` read from the sheets. On each message that satisfies the identities, two facts
hold.

* The decoded run has the extracted length.
* The decoded run meets `SourcePremises` at the semantic instance's program, with the identities
  as acceptance.

Why the identities are acceptance here: they are what the verifier certifies on an accepting
run. `handoffOf x message` is the image stage's data in this run.
`crates/binary-jolt-verifier/src/verifier/entry.rs:136` (`verify`) -/
def ExtractionPremises (typing : ∀ configuration, RecordTyping (fullSet configuration))
    (decodeRun : BitTableInstance s → (committedBundle s).Data → RunView s)
    (Identities : PublicStatement s × (programBundle s).Data → WitnessMessage s → Prop)
    (steps : PublicStatement s × (programBundle s).Data → TraceSheets s → ℕ)
    (handoffOf : (x : PublicStatement s × (programBundle s).Data) → WitnessMessage s →
      (key : ValidMetadata s.configuration) →
      (fits : key.imageStart.toNat + 2 ^ key.logImageWords ≤
        2 ^ Protocol.Tables.logKRam x.1.frame.widths) →
      ImageHandoff key (Protocol.Tables.logKRam x.1.frame.widths) fits) : Prop :=
  ∀ x message, Identities x message →
    (decodeRun (semanticInstance x.1 x.2) (x.2, message)).length = steps x message.1 ∧
      SourcePremises (typing s.configuration) x.1.frame.panic (s.headerAt x.1.frame.finalPc)
        x.1.frame (adviceBytesOf s.adviceRegion message.2)
        (decodeRun (semanticInstance x.1 x.2) (x.2, message)) (Identities x message)
        (handoffOf x message) s.index (semanticInstance x.1 x.2).program

variable {Identities : PublicStatement s × (programBundle s).Data → WitnessMessage s → Prop}
  {steps : PublicStatement s × (programBundle s).Data → TraceSheets s → ℕ}
  {handoffOf : (x : PublicStatement s × (programBundle s).Data) → WitnessMessage s →
    (key : ValidMetadata s.configuration) →
    (fits : key.imageStart.toNat + 2 ^ key.logImageWords ≤
      2 ^ Protocol.Tables.logKRam x.1.frame.widths) →
    ImageHandoff key (Protocol.Tables.logKRam x.1.frame.widths) fits}

/-- **The extraction premises give the full relation.** On a message that satisfies the
identities, the extracted witness `extractWith steps` is a witness of `FullRelation` at
`semanticInstance x.1 x.2`.

The proof reads no `Replay`: it uses the run's length and `SourcePremises.sourcesFollowed`. -/
theorem fullRelation_of_sourcePremises
    (premises : ExtractionPremises typing decodeRun Identities steps handoffOf)
    (x : PublicStatement s × (programBundle s).Data) (message : WitnessMessage s)
    (identities : Identities x message) :
    FullRelation typing s x (extractWith steps x message) := by
  obtain ⟨length, sources⟩ := premises x message identities
  have runs := (sources.sourcesFollowed identities).programRuns
  rw [length] at runs
  exact runs

/-- **The replay that the extraction premises build.** Its identities and step count are the
given ones. Its `replays` field is `fullRelation_of_sourcePremises`. -/
def replayOfSourcePremises
    (premises : ExtractionPremises typing decodeRun Identities steps handoffOf) :
    Replay typing s where
  Identities := Identities
  steps := steps
  replays := fullRelation_of_sourcePremises premises

/-- **The decoded run agrees with the replay that the premises build.** This is
`DecodeRunAgrees` for `replayOfSourcePremises`.
`crates/binary-jolt-verifier/src/verifier/entry.rs:136` (`verify`) -/
theorem decodeRunAgrees_of_sourcePremises
    (premises : ExtractionPremises typing decodeRun Identities steps handoffOf) :
    DecodeRunAgrees (replayOfSourcePremises premises) decodeRun := fun x message identities =>
  ⟨(premises x message identities).1,
    (premises x message identities).2.sourcesFollowed identities⟩

end Extraction

end BinaryJoltQed.Piop.Composition.Full.Program
