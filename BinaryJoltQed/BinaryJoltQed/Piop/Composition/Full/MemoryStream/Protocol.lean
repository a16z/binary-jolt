import BinaryJoltQed.Piop.Composition.Full.AdviceStage.Certificate
import BinaryJoltQed.Piop.Composition.Full.Program.Proofs.ImageCertified
import BinaryJoltQed.Piop.Memory.Value.Proofs.GenesisRecord

/-!
# The memory stream as one composed protocol

Rust runs three batches after `memory.read`, in this order
(`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:45`, `verify`).

1. `memory.image`, when the key has a static geometry and the role has no input (`stream.rs:45`).
2. The advice batch, when the proof has advice and starts from genesis (`stream.rs:51`).
3. `memory.value`, which reads the image claim and the advice evaluation (`stream.rs:67`).

The two gates are facts of the shape. This module takes them as two Booleans, `hasImage` and
`hasAdvice`, and defines the stream for all four cases. A batch that is off is an empty step.

All three batches read one oracle bundle, the value stage's. The image view and the advice table
are views of it. The stream carries one record, `StreamRecord`: the read record, the image
batch's output and the advice batch's output. The value stage reads its genesis term from that
record (`streamSource`). So the wiring of Rust's `stream.rs:67` to `stream.rs:75` is part of the
definition here.

Continuation requests run between the advice and value batches in Rust (`stream.rs:58`). The
full configuration runs from genesis, so they are out of scope here.

## Main definitions

* `StreamConfig`: the value stage's configuration with the image view and the advice table.
* `StreamRecord`: the record that the stream carries.
* `imageStep`, `adviceStep`: the image and advice batches, or an empty step.
* `streamView`, `streamSource`: how the value stage reads the record.
* `memoryStream`: the three steps composed, for each pair of gates.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full.MemoryStream

open scoped ENNReal
open Interactive Interaction PFunctor
open BinaryJoltQed.Verifier.Transcript (F128)
open BinaryJoltQed.Piop.Memory.Image (ImageShape ImageView ImagePoint ImageOutput imageBatch
  imageBatchProtocolSpec)
open BinaryJoltQed.Piop.Memory.Advice (CheckedConfig InputStatement OutputStatement
  adviceProtocolSpec)
open BinaryJoltQed.Piop.Memory.Value (ValueConfig UpstreamView GenesisSource ImageSource
  ValueClaims projectInput genesisProtocol valueEvaluationProtocolSpec)

/-- **The configuration of the memory stream.** It is the value stage's configuration, with the
image table and the advice table as views of the same committed data.

* `value`: the value stage's configuration. Its oracle bundle holds every table.
* `imageRowBits`, `imageStart`, `imageFits`, `imageCells`: the image table and where it sits.
* `adviceShape`, `adviceTable` and the three bounds: the advice batch's checked configuration.
* `inputWords`: the public input words of the starting RAM.
* `publicImage`: the public image words, read when the image batch is off.

`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:21` (`verify`) -/
structure StreamConfig where
  /-- The value stage's configuration. -/
  value : ValueConfig
  /-- The number of row bits of the image table. -/
  imageRowBits : ℕ
  /-- The word address where the image starts. -/
  imageStart : ℕ
  /-- The image lies inside the RAM. -/
  imageFits : imageStart + 2 ^ (2 + imageRowBits) ≤ 2 ^ value.logKRam
  /-- The image table in the committed data. -/
  imageCells : value.Oracle.Data → Fin (2 ^ imageRowBits) → Fin 256 → F128
  /-- The advice shape of the statement. -/
  adviceShape : Spec.Full.Epoch1.AdviceShape
  /-- The advice table in the committed data. -/
  adviceTable : value.Oracle.Data → Fin (2 ^ adviceShape.toRegion.logRows) → Fin 256 → F128
  /-- The RAM address point has at least $w$ coordinates. -/
  variables_le : adviceShape.logWords ≤ value.logKRam
  /-- The RAM address point has at most 61 coordinates. -/
  address_le : value.logKRam ≤ 61
  /-- The advice capacity ends inside the RAM. -/
  inRam : adviceShape.InRam value.logKRam
  /-- The public input words of the starting RAM. -/
  inputWords : Fin (2 ^ value.logKRam) → BitVec 64
  /-- The public image words, read when the image batch is off. -/
  publicImage : Fin (2 ^ value.logKRam) → BitVec 64

namespace StreamConfig

variable (s : StreamConfig)

/-- The image shape of the stream: the value stage's RAM, with the stream's image table. -/
@[reducible] def imageShape : ImageShape where
  logKRam := s.value.logKRam
  rowBits := s.imageRowBits
  start := s.imageStart
  fits := s.imageFits

/-- The image table as a view of the committed data. -/
@[reducible] def imageView : ImageView s.value.Oracle s.imageShape := ⟨s.imageCells⟩

/-- The advice batch's checked configuration on the committed data. -/
@[reducible] def checked : CheckedConfig where
  shape := s.adviceShape
  logKRam := s.value.logKRam
  Oracle := s.value.Oracle
  table := s.adviceTable
  variables_le := s.variables_le
  address_le := s.address_le
  inRam := s.inRam

end StreamConfig

variable (s : StreamConfig) {R : Type}

/-- **The record that the stream carries.** The read record of `memory.read`, the image batch's
output when it runs, and the advice batch's output when it runs.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:45`,
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:51` (`verify`) -/
structure StreamRecord (R : Type) where
  /-- The read record of `memory.read`. -/
  read : R
  /-- The image batch's output, or `none` when it is off. -/
  image : Option (ImageOutput s.imageShape)
  /-- The advice batch's output, or `none` when it is off. -/
  advice : Option (OutputStatement s.checked.toConfig Unit)

variable {s}

/-- **The read point of a record**: the RAM address point $a$ and the bit point $p$ that the
value stage reads. The image and advice batches start at this point.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:28`,
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:49` (`verify`) -/
def readPoint (view : UpstreamView s.value R) (record : R) : ImagePoint s.imageShape :=
  ⟨(projectInput view record).aRam, (projectInput view record).p⟩

/-- **The advice batch's input on a record**: the read point, with no carried record.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:54` (`verify`) -/
def adviceInput (view : UpstreamView s.value R) (record : R) :
    InputStatement s.checked.toConfig Unit :=
  ⟨(), (projectInput view record).aRam, (projectInput view record).p⟩

variable (s)

/-- The image step's protocol: the image batch then an empty step, or only an empty step. -/
def imageSpec : Bool → OracleProtocolSpec
  | true => FreeM.append (imageBatchProtocolSpec s.imageShape) fun _ => OracleProtocolSpec.done
  | false => OracleProtocolSpec.done

/-- The advice step's protocol: the advice batch then an empty step, or only an empty step. -/
def adviceSpec : Bool → OracleProtocolSpec
  | true => FreeM.append (adviceProtocolSpec s.checked.toConfig.region.logWords) fun _ =>
      OracleProtocolSpec.done
  | false => OracleProtocolSpec.done

/-- The stream's protocol: the image step, the advice step, then the value stage. -/
def streamSpec (hasImage hasAdvice : Bool) : OracleProtocolSpec :=
  FreeM.append (FreeM.append (imageSpec s hasImage) fun _ => adviceSpec s hasAdvice) fun _ =>
    valueEvaluationProtocolSpec s.value.logT s.value.portCount

instance imageSpec_uniform (b : Bool) : Choreo.HasUniformChallenges (imageSpec s b) := by
  cases b <;> unfold imageSpec <;> infer_instance

instance adviceSpec_uniform (b : Bool) : Choreo.HasUniformChallenges (adviceSpec s b) := by
  cases b <;> unfold adviceSpec <;> infer_instance

instance streamSpec_uniform (hasImage hasAdvice : Bool) :
    Choreo.HasUniformChallenges (streamSpec s hasImage hasAdvice) := by
  unfold streamSpec
  infer_instance

variable {s}

/-- **The image step.** With `hasImage`, the image batch runs at the read point and its output
goes into the record. Without it, the step is empty and the record has no image output.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:45` (`verify`) -/
def imageStep (view : UpstreamView s.value R) : (hasImage : Bool) →
    Choreo.OracleScript R s.value.Oracle (StreamRecord s R) s.value.Oracle (imageSpec s hasImage)
      Unit Unit
  | true => fun record => (imageBatch s.imageView (readPoint view record)).bind fun out =>
      Choreo.done ⟨record, some out, none⟩ (OracleMap.id _)
  | false => fun record => Choreo.done ⟨record, none, none⟩ (OracleMap.id _)

/-- **The advice step.** With `hasAdvice`, the advice batch runs at the read point and its output
goes into the record. Without it, the step is empty and keeps the record.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:51` (`verify`) -/
def adviceStep (view : UpstreamView s.value R) : (hasAdvice : Bool) →
    Choreo.OracleScript (StreamRecord s R) s.value.Oracle (StreamRecord s R) s.value.Oracle
      (adviceSpec s hasAdvice) Unit Unit
  | true => fun record =>
      (Memory.Advice.«protocol» s.checked.toConfig Unit (adviceInput view record.read)).bind
        fun out => Choreo.done { record with advice := some out } (OracleMap.id _)
  | false => fun record => Choreo.done record (OracleMap.id _)

/-- **How the value stage reads the stream's record**: as `view` reads its read record.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:67` (`verify`) -/
def streamView (view : UpstreamView s.value R) : UpstreamView s.value (StreamRecord s R) where
  registersVal record := view.registersVal record.read
  ramVal record := view.ramVal record.read
  ramFinal record := view.ramFinal record.read
  readPoint record := view.readPoint record.read
  routerPoint record := view.routerPoint record.read
  γp record := view.γp record.read

/-- **Where the value stage's genesis term comes from.** The image part is the image batch's
claim when it ran, else the public image. The advice part is the advice batch's evaluation when
it ran, else none. This is Rust's wiring: `image.as_ref()` and `advice_eval` go straight into
`memory.value`.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:72`,
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:75` (`verify`) -/
def streamSource : GenesisSource s.value (StreamRecord s R) where
  inputWords := s.inputWords
  image record := match record.image with
    | some out => .checkedClaim out.claim
    | none => .publicImage s.publicImage
  advice record := record.advice.map (·.evaluation)

/-- **The value stage of the stream**: `memory.value` with the genesis term read from the
record.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:67` (`verify`) -/
def valueStep (view : UpstreamView s.value R) :
    Choreo.OracleScript (StreamRecord s R) s.value.Oracle
      (StreamRecord s R × ValueClaims s.value) s.value.Oracle
      (valueEvaluationProtocolSpec s.value.logT s.value.portCount) Unit Unit :=
  genesisProtocol s.value (streamView view) (streamSource.termAt (streamView view))

/-- **The memory stream.** The image step, the advice step and the value stage, in Rust's order.
`hasImage` and `hasAdvice` are the shape's two gates. The four cases are the four pairs of
Booleans.

How to read the Lean: the input is the read record of `memory.read`. The output is the stream's
record and the value stage's claims. The oracle data is the value stage's throughout.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:21` (`verify`) -/
def memoryStream (view : UpstreamView s.value R) (hasImage hasAdvice : Bool) :
    Choreo.OracleScript R s.value.Oracle (StreamRecord s R × ValueClaims s.value) s.value.Oracle
      (streamSpec s hasImage hasAdvice) Unit Unit :=
  fun record => ((imageStep view hasImage record).bind (adviceStep view hasAdvice)).bind
    (valueStep view)

end BinaryJoltQed.Piop.Composition.Full.MemoryStream
