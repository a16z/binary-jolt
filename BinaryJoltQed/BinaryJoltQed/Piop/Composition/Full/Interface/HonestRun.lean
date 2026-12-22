import BinaryJoltQed.Spec.Full.Epoch1.Relation

/-!
# The honest input of completeness

Soundness proves the conditional relation `HaltingRun`. For a committed key it says that every
program the table encodes halts. If the table encodes no program, that holds with any witness.
No execution then exists from which an honest prover could commit records. So the conditional
relation cannot be the input of completeness.

This file states the honest input. For a public program, it is a halting run of that program.
For a committed key, it is a source program, a proof that the table encodes it, and a halting
run of that program. Soundness keeps the conditional relation.

## Main definitions

* `CommittedExecution`: a program that a committed table encodes, with a halting run of it.
* `HonestProgramRun`: the honest run of a public program or of a committed table.
* `HonestRun`: the honest input of a full instance and witness.

## Main results

* `honestProgramRun_publicProgram`: for a public program, the honest run is the relation's run.
* `programRuns_of_committedExecution`: if the table encodes only one program, an honest
  execution satisfies the conditional relation.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full

open Bytecode
open BinaryJoltQed.Full (InstructionSet fullSet fullHaltSelector)
open BinaryJoltQed.Spec.Full.Epoch1

/-- **A program that the committed table encodes, with a halting run of it.** This is the
honest input for a committed key. The prover knows the source program behind the key.

* `program` is the source program.
* `encodes` says that the committed table encodes it.
* `runs` is its halting run of `n` steps from its own image and the advice bytes.

The arguments are those of `ProgramRuns` in the committed case.
`crates/binary-jolt-verifier/src/key.rs::ProgramKey` -/
structure CommittedExecution (I : InstructionSet) (oracle : CommittedOracle I)
    (typing : RecordTyping I) (halts : BinaryJoltQed.Full.HaltSelector I) (panic : Bool)
    {configuration : Configuration} {t : ℕ} (header : BinaryJoltQed.Spec.Epoch1.Header configuration t)
    (frame : Frame) (advice : Option AdviceShape) (bytes : AdviceBytes advice) (n : ℕ)
    {key : _} (table : oracle.Table (configuration := configuration) key) where
  /-- The source program behind the key. -/
  program : CommittedSource I
  /-- The committed table encodes it. -/
  encodes : oracle.Encodes key table program
  /-- It runs `n` steps from its image and the advice, and halts as the header says. -/
  runs : RunsTo I typing halts panic header frame noRows
    (memoryOf advice program.imageWord bytes) program.code n

/-- **The honest run of a program.** For a public program, it is the halting run of the source
program, as in `ProgramRuns`. For a committed table, it is a `CommittedExecution`: a program the
table encodes, with its halting run.

The committed case differs from `ProgramRuns` on purpose. `ProgramRuns` asks every encoded
program to halt, which holds when none is encoded. This asks for one encoded program that does.
`crates/binary-jolt-verifier/src/program.rs::Program` -/
def HonestProgramRun (I : InstructionSet) (oracle : CommittedOracle I) (typing : RecordTyping I)
    (halts : BinaryJoltQed.Full.HaltSelector I) (panic : Bool) {configuration : Configuration}
    {t : ℕ} (header : BinaryJoltQed.Spec.Epoch1.Header configuration t) (frame : Frame)
    (advice : Option AdviceShape) (bytes : AdviceBytes advice) (n : ℕ) :
    (index : ProgramIndex configuration) → ProgramData I oracle configuration frame index → Prop
  | .publicProgram, program =>
    RunsTo I typing halts panic header frame program.rows
      (memoryOf advice (imageMemory program.image) bytes) program.source n
  | .committed _, table =>
    Nonempty (CommittedExecution I oracle typing halts panic header frame advice bytes n table)

/-- **The honest input of completeness** for the instance `i` and the witness `w`. It is the
honest run of the instance's program, with the arguments that `HaltingRun` uses.

Completeness and honest commitment take this input. Soundness keeps `HaltingRun`.
`crates/binary-jolt-verifier/src/verifier/entry.rs::verify` -/
def HonestRun (sup : Supplement) {s : Shape}
    (i : Instance (fullSet s.configuration) (sup.oracle s.configuration) s) (w : Witness s) :
    Prop :=
  HonestProgramRun (fullSet s.configuration) (sup.oracle s.configuration)
    (sup.typing s.configuration) (fullHaltSelector s.configuration) i.frame.panic
    (s.headerAt i.frame.finalPc) i.frame s.adviceRegion w.2 w.1 s.index i.program

section Agreement

variable {I : InstructionSet} {oracle : CommittedOracle I} {typing : RecordTyping I}
  {halts : BinaryJoltQed.Full.HaltSelector I} {panic : Bool} {configuration : Configuration}
  {t : ℕ} {header : BinaryJoltQed.Spec.Epoch1.Header configuration t} {frame : Frame}
  {advice : Option AdviceShape} {bytes : AdviceBytes advice} {n : ℕ}

/-- **For a public program, the honest run is the relation's run.** Both are the halting run of
the source program. -/
theorem honestProgramRun_publicProgram
    (program : ProgramData I oracle configuration frame .publicProgram) :
    HonestProgramRun I oracle typing halts panic header frame advice bytes n .publicProgram
      program ↔
      ProgramRuns I oracle typing halts panic header frame advice bytes n .publicProgram
        program :=
  Iff.rfl

/-- **One encoded program gives the conditional relation.** Suppose the table encodes no other
program. Then the honest execution satisfies `ProgramRuns`, since every encoded program is the
honest one. -/
theorem programRuns_of_committedExecution {key : _}
    {table : oracle.Table (configuration := configuration) key}
    (x : CommittedExecution I oracle typing halts panic header frame advice bytes n table)
    (unique : ∀ other, oracle.Encodes key table other → other = x.program) :
    ProgramRuns I oracle typing halts panic header frame advice bytes n (.committed key)
      table := by
  intro other encodes
  rw [unique other encodes]
  exact x.runs

end Agreement

end BinaryJoltQed.Piop.Composition.Full
