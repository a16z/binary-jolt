import BinaryJoltQed.Piop.Composition.Full.MemoryStream.Wiring

/-!
# One certificate for the memory stream

The stream's bad event: the read claims fail the RAM identities with the true starting RAM, yet
the stream accepts with true partials and true value outputs. The true starting RAM is
$X \oplus A \oplus I$: input, advice and image words, with $A = 0$ without advice and $I$ the
public image without the image batch.

The certificate's error is the image batch's error, then the advice batch's, then the value
stage's (`streamErrors`). An empty step costs nothing.

Why it should hold. Outside the image batch's bad event the image claim is right. Outside the
advice batch's bad event the advice evaluation is right. Then the genesis term is the true one
(`genesisTerm_eq_of_streamRight`), with no wiring premise. So the value stage starts outside its
input language, and `genesis_round_by_round_sound` bounds the rest.

`memoryStreamChecked` (in `MemoryStream.Soundness`) proves it.

## Main definitions

* `imageErrors`, `adviceErrors`, `streamErrors`: the stream's errors at each challenge.
* `startingWords`: the true starting RAM, $X \oplus A \oplus I$.
* `StartsRight`: the read claims satisfy the identities with the true starting RAM.
* `StreamAccepts`: true value outputs and true partials of both batches.
* `MemoryStreamChecked`: the stream's certificate.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full.MemoryStream

open scoped ENNReal
open Interactive Interaction PFunctor
open BinaryJoltQed.Protocol (lift)
open BinaryJoltQed.Verifier.Transcript (F128)
open BinaryJoltQed.Protocol.EvalContext (mleAt)
open BinaryJoltQed.Piop.Memory.Image (imageBatchProtocolSpec imageBatchError
  imagePartialOutput)
open BinaryJoltQed.Piop.Memory.Advice (adviceProtocolSpec adviceRoundError truePartials)
open BinaryJoltQed.Piop.Memory.Value (ImageEncodes UpstreamView projectInput genesisInputLanguage
  recordOutputLanguage valueEvaluationProtocolSpec valueEvaluationRoundError)

variable (s : StreamConfig) {R : Type}

/-- **The image step's errors**: the image batch's `imageBatchError`, or nothing when it is off.
`crates/binary-jolt-verifier/src/stages/memory/image/verify.rs:110` (`verify_stream`) -/
def imageErrors : (hasImage : Bool) → ChallengeNode oracleRoles (imageSpec s hasImage) → ℝ≥0∞
  | true => combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (imageBatchProtocolSpec s.imageShape)
      (fun _ => OracleProtocolSpec.done) (imageBatchError s.imageShape) fun _ _ => 0
  | false => fun _ => 0

/-- **The advice step's errors**: the advice batch's `adviceRoundError`, or nothing when it is
off.
`crates/binary-jolt-verifier/src/advice/reduction.rs:278` (`verify_stream`) -/
def adviceErrors : (hasAdvice : Bool) → ChallengeNode oracleRoles (adviceSpec s hasAdvice) → ℝ≥0∞
  | true => combineDraw (m := fun _ => ℝ≥0∞) oracleRoles
      (adviceProtocolSpec s.checked.toConfig.region.logWords)
      (fun _ => OracleProtocolSpec.done) (adviceRoundError s.checked.toConfig.region.logWords)
      fun _ _ => 0
  | false => fun _ => 0

/-- **The stream's errors**: the image step's, then the advice step's, then the value stage's
`valueEvaluationRoundError`.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:21` (`verify`) -/
def streamErrors (hasImage hasAdvice : Bool) :
    ChallengeNode oracleRoles (streamSpec s hasImage hasAdvice) → ℝ≥0∞ :=
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles
    (FreeM.append (imageSpec s hasImage) fun _ => adviceSpec s hasAdvice)
    (fun _ => valueEvaluationProtocolSpec s.value.logT s.value.portCount)
    (combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (imageSpec s hasImage)
      (fun _ => adviceSpec s hasAdvice) (imageErrors s hasImage) fun _ => adviceErrors s hasAdvice)
    fun _ => valueEvaluationRoundError s.value.logT s.value.portCount

/-- **The true starting RAM**, $X \oplus A \oplus I$. $A$ is the advice RAM with advice, else
zero. $I$ is the committed image with the image batch, else the public image.
`crates/binary-jolt-verifier/src/stages/memory/value/val_evaluation.rs:285` (`with_advice_eval`) -/
def startingWords (hasImage hasAdvice : Bool) (advice imageWords : ℕ → BitVec 64) :
    Fin (2 ^ s.value.logKRam) → BitVec 64 :=
  fun k => s.inputWords k ^^^ (if hasAdvice then advice k.val else 0) ^^^
    (if hasImage then imageWords k.val else s.publicImage k)

variable {s}

/-- **The read claims are right.** The read record satisfies the register identity and both RAM
identities, with the genesis term the evaluation of `words` at the record's RAM point.
`crates/binary-jolt-verifier/src/claims/val_evaluation.rs:251` (`input_expression`) -/
def StartsRight (view : UpstreamView s.value R) (words : Fin (2 ^ s.value.logKRam) → BitVec 64)
    (record : R) (data : s.value.Oracle.Data) : Prop :=
  (record, data) ∈ genesisInputLanguage s.value view
    (fun r => mleAt (projectInput view r).aRam fun k => lift (words k) (projectInput view r).p)
    fun _ _ => True

/-- **The stream accepts with true outputs.** The value stage's claims are true openings. The
image batch's partials are the committed table's, and so are the advice batch's. The later
openings check the partials.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:67` (`verify`) -/
def StreamAccepts (view : UpstreamView s.value R)
    (out : StreamRecord s R × Memory.Value.ValueClaims s.value) (data : s.value.Oracle.Data) :
    Prop :=
  (out, data) ∈ recordOutputLanguage s.value (streamView view) (fun _ _ => True) ∧
    (∀ image, out.1.image = some image → (image, data) ∈ imagePartialOutput s.imageView) ∧
    ∀ advice, out.1.advice = some advice →
      advice.partials = truePartials s.checked.toConfig data advice.rowPoint (advice.columnPoint 7)

variable (s)

/-- **The memory stream's certificate.** For each pair of gates, read view, advice RAM, image
words, read record and committed data: let the tables encode the advice and image RAMs. If the
read claims are wrong for the true starting RAM, the stream accepts with true outputs only after
a bad challenge. A challenge costs `streamErrors`.

How to read the Lean: `Router.Slots.Checked s d state post err` with `state` the right start and
`post` acceptance with true outputs. A host composes it with `Router.Slots.Checked.bind`.

Why each premise is there: `encodesAdvice` turns the batch's right evaluation into the advice
RAM's (`CheckedConfig.adviceEvalAt_eq_mleAt`). `encodesImage` does the same for the image claim
(`imageClaimValue_eq_mleAt`).

`memoryStreamChecked` proves it.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:21` (`verify`) -/
def MemoryStreamChecked : Prop :=
  ∀ (R : Type) (view : UpstreamView s.value R) (hasImage hasAdvice : Bool)
    (advice imageWords : ℕ → BitVec 64) (record : R) (data : s.value.Oracle.Data),
    (hasAdvice = true → s.checked.toConfig.Encodes data advice) →
    (hasImage = true → ImageEncodes s.imageView data imageWords) →
    Router.Slots.Checked (memoryStream view hasImage hasAdvice record) data
      (StartsRight view (startingWords s hasImage hasAdvice advice imageWords) record data)
      (StreamAccepts view) (streamErrors s hasImage hasAdvice)

end BinaryJoltQed.Piop.Composition.Full.MemoryStream
