import BinaryJoltQed.Piop.Composition.Full.Program.CommittedImage
import BinaryJoltQed.Piop.Memory.Image.Proofs.Batch
import BinaryJoltQed.Piop.Memory.Value.Proofs.Genesis

/-!
# From the image batch to the source words

With a committed program, the batch `memory.image` checks the image claim against the image face.
`Memory.Image.imageBatch_secure` proves what an accepted run gives: the returned claim is the true
claim `imageClaimValue` of the face, up to the batch's error. This module takes the next step.
If the face encodes the source words (`ReadsCommittedImage`), that claim is the evaluation of the
source words at the batch's point. This is the value that `memory.value` adds as its image term.

Three pieces make the step.

* The image face as the batch's table: `committedImageShape` and `committedImageView`.
* The encoding facts in the batch's form: `ReadsCommittedImage.imageEncodes` gives
  `Memory.Value.ImageEncodes`, so `Memory.Value.imageClaimValue_eq_mleAt` applies.
* The checked claim: with the carried claim `trueImageClaim`, every input is in the batch's input
  language. So round-by-round soundness reaches outputs whose claim is the source evaluation.

The column values that the batch hands to the static opening are the column values of the face
(`imageColumnValues_eq_columnValue`). So the column query of `Program.Oracle` checks them.

## Main definitions

* `committedImageShape`, `committedImageView`: the image face of a committed table as the
  image batch's table.
* `trueImageClaim`: the carried claim "the claim is the true claim".

## Main statements

* `ReadsCommittedImage.imageEncodes`, `ReadsCommittedImage.imageClaimValue_eq`: the true claim is
  the evaluation of the image words.
* `imageColumnValues_eq_columnValue`: the batch's column values are those of the image face.
* `committedImageBatch_round_by_round_sound`: the image batch is sound from every input to the
  outputs whose claim is true.
* `ReadsCommittedImage.checkedClaim_eq`, `EncodesSource.checkedClaim_eq`: such an output's claim
  is the evaluation of the source words.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full.Program

open scoped ENNReal
open Interactive MvPolynomial
open BinaryJoltQed.Bytecode (Configuration)
open BinaryJoltQed.Verifier.Transcript (F128)
open BinaryJoltQed.Full (InstructionSet)
open BinaryJoltQed.Spec.Full.Epoch1 (ValidMetadata CommittedSource)
open BinaryJoltQed.Protocol (lift)
open BinaryJoltQed.Protocol.EvalContext (mleAt)
open BinaryJoltQed.Protocol.Tables (ofBool)
open BinaryJoltQed.Piop.Memory.Image (ImageShape ImageView ImagePoint ImageOutput imageBatch
  imageBatchError imageClaimValue imageColumnValues imageColumnPolynomial imageBatchInput
  imageCarriedOutput imageBatch_round_by_round_sound)
open BinaryJoltQed.Piop.Memory.Value (ImageEncodes imageClaimValue_eq_mleAt)

open private eval_MLE' from BinaryJoltQed.Piop.Memory.Value.Proofs.Genesis

variable {cfg : Configuration}

/-! ### The image face as the batch's table -/

/-- **The image shape of a committed key.** The image starts at the key's image start. It has
$2^{m-2}$ rows of four words, the rows of the image face. The RAM has $2^{\mathtt{logKRam}}$ words.

Why `fits` is there: the image batch needs the image inside the RAM. Rust's statement check
rejects a key whose image leaves the RAM.
`crates/binary-jolt-verifier/src/statement.rs:702` (`ImageOutsideRam` check) -/
def committedImageShape (key : ValidMetadata cfg) (logKRam : ℕ)
    (fits : key.imageStart.toNat + 2 ^ key.logImageWords ≤ 2 ^ logKRam) : ImageShape where
  logKRam := logKRam
  rowBits := (StaticShape.ofKey key).rowBits .image
  start := key.imageStart.toNat
  fits := by
    have two : 2 ≤ key.logImageWords := key.imageRange.1
    change key.imageStart.toNat + 2 ^ (2 + (key.logImageWords - 2)) ≤ 2 ^ logKRam
    rwa [show 2 + (key.logImageWords - 2) = key.logImageWords by omega]

/-- **The image face of a committed table, read by the image batch.** Cell $(r, \ell)$ is bit
$\ell$ of row $r$ of the image face, as the field element 0 or 1. The oracle data is the
committed table itself.
`crates/binary-jolt-verifier/src/claims/image_init.rs:99` (`output_expression`) -/
def committedImageView (key : ValidMetadata cfg) (logKRam : ℕ)
    (fits : key.imageStart.toNat + 2 ^ key.logImageWords ≤ 2 ^ logKRam) :
    ImageView (programSlot (StaticShape.ofKey key)).bundle (committedImageShape key logKRam fits)
    where
  cells table row lane := ofBool (table .image row lane)

variable {key : ValidMetadata cfg} {logKRam : ℕ}
  {fits : key.imageStart.toNat + 2 ^ key.logImageWords ≤ 2 ^ logKRam}
  {table : CommittedTable (StaticShape.ofKey key)} {imageWord : ℕ → BitVec 64}

/-! ### The true claim is the evaluation of the image words -/

/-- **The image facts give the batch's encoding facts.** Let a view of the image batch read the
image face of `table`. If `imageWord` has the image facts of `table`, the view encodes
`imageWord` in the sense of `Memory.Value.ImageEncodes`.

Read `face` as: cell $(r, \ell)$ of the view is bit $\ell$ of row $r$ of the image face.
`committedImageView` satisfies it by definition.
`crates/binary-jolt-verifier/src/public/image_init.rs:44` (`word_weights`) -/
theorem ReadsCommittedImage.imageEncodes {O : OracleBundle}
    {view : ImageView O (committedImageShape key logKRam fits)} {data : O.Data}
    (reads : ReadsCommittedImage key table imageWord)
    (face : ∀ row lane, view.cells data row lane = ofBool (table .image row lane)) :
    ImageEncodes view data imageWord where
  cell row lane := by
    rw [face, ofBool, ← reads.inside row lane]
    simp only [committedImageShape, Memory.Image.wordIndex, Memory.Image.bitIndex, Nat.add_assoc]
  support k nonzero := by
    have two : 2 ≤ key.logImageWords := key.imageRange.1
    have words : 2 + (committedImageShape key logKRam fits).rowBits = key.logImageWords := by
      change 2 + (key.logImageWords - 2) = key.logImageWords
      omega
    have start : (committedImageShape key logKRam fits).start = key.imageStart.toNat := rfl
    rw [words, start]
    by_contra out
    exact nonzero (reads.outside k (by omega))

/-- **The true image claim is the evaluation of the image words.** Let a view read the image face
of `table`, and let `imageWord` have the image facts of `table`. Then the true claim at
$(a, r)$ is $\tilde M(a, r)$, for $M$ the RAM that holds `imageWord`.

The right side is the image term that `memory.value` needs: the extension of the image words.
`crates/binary-jolt-verifier/src/claims/image_init.rs:99` (`output_expression`) -/
theorem ReadsCommittedImage.imageClaimValue_eq {O : OracleBundle}
    {view : ImageView O (committedImageShape key logKRam fits)} {data : O.Data}
    (reads : ReadsCommittedImage key table imageWord)
    (face : ∀ row lane, view.cells data row lane = ofBool (table .image row lane))
    (point : ImagePoint (committedImageShape key logKRam fits)) :
    imageClaimValue view point data =
      mleAt point.addressPoint fun k => lift (imageWord k.val) point.bitPoint :=
  imageClaimValue_eq_mleAt view data imageWord (reads.imageEncodes face) point

/-- **The batch's column values are those of the image face.** Let a view read the image face
of `table`. At every row point, the true column values of the batch are the column values of the
image face. So the column query of the committed table checks the batch's column claims.
`crates/binary-jolt-verifier/src/whir/bridge.rs:12` (`slice_claims`) -/
theorem imageColumnValues_eq_columnValue {O : OracleBundle}
    {view : ImageView O (committedImageShape key logKRam fits)} {data : O.Data}
    (face : ∀ row lane, view.cells data row lane = ofBool (table .image row lane))
    (rowPoint : Fin (committedImageShape key logKRam fits).rowBits → F128) :
    imageColumnValues view data rowPoint = columnValue table .image rowPoint := by
  funext lane
  rw [imageColumnValues, imageColumnPolynomial, eval_MLE']
  exact congrArg (mleAt rowPoint) (funext fun row => face row lane)

/-! ### The checked claim -/

/-- **The carried claim "the claim is true".** At point `point`, the value `v` is the true image
claim of the data. Carried through the image batch, it marks outputs whose claim is the true one.
`crates/binary-jolt-verifier/src/stages/memory/image/verify.rs:47`
(`Output::checked_ram_initial_image`) -/
def trueImageClaim {O : OracleBundle} {shape : ImageShape} (view : ImageView O shape) :
    ImagePoint shape → F128 → O.Data → Prop :=
  fun point v data => v = imageClaimValue view point data

/-- Every input of the image batch carries the true claim. -/
theorem imageBatchInput_trueImageClaim {O : OracleBundle} {shape : ImageShape}
    (view : ImageView O shape) : imageBatchInput view (trueImageClaim view) = Set.univ :=
  Set.eq_univ_of_forall fun _ => rfl

/-- **The image batch is sound to the true claim.** From every input, the verifier with uniform
challenges is round-by-round sound to the outputs whose claim is the true claim. Those outputs
also have true partial claims for the static opening. The errors are those of `imageBatchError`.

This is `Memory.Image.imageBatch_round_by_round_sound` with the carried claim `trueImageClaim`.
`crates/binary-jolt-verifier/src/stages/memory/image/verify.rs:110` (`verify_stream`) -/
theorem committedImageBatch_round_by_round_sound {O : OracleBundle} {shape : ImageShape}
    (view : ImageView O shape) :
    (Choreo.oracleVerifier (imageBatch view)).rbrSoundness Set.univ
      (imageCarriedOutput view (trueImageClaim view)) (imageBatchError shape) := by
  rw [← imageBatchInput_trueImageClaim view]
  exact imageBatch_round_by_round_sound view (trueImageClaim view)

/-- **A checked claim is the evaluation of the image words.** Let an output of the image batch
carry the true claim. Let its view read the image face of `table`, and let `imageWord` have the
image facts of `table`. Then the output's claim is $\tilde M(a, r)$ at the output's point.

`committedImageBatch_round_by_round_sound` gives such outputs, up to the batch's error.
`crates/binary-jolt-verifier/src/stages/memory/image/verify.rs:47`
(`Output::checked_ram_initial_image`) -/
theorem ReadsCommittedImage.checkedClaim_eq {O : OracleBundle}
    {view : ImageView O (committedImageShape key logKRam fits)}
    {output : ImageOutput (committedImageShape key logKRam fits) × O.Data}
    (reads : ReadsCommittedImage key table imageWord)
    (face : ∀ row lane, view.cells output.2 row lane = ofBool (table .image row lane))
    (checked : output ∈ imageCarriedOutput view (trueImageClaim view)) :
    output.1.claim =
      mleAt output.1.addressPoint fun k => lift (imageWord k.val) output.1.bitPoint :=
  checked.1.trans (reads.imageClaimValue_eq face output.1.point)

/-- **A checked claim is the evaluation of the source's image words.** Let `table` encode
`source` under `key`. Let an output of the image batch on `table` carry the true claim. Then its
claim is $\tilde M(a, r)$, for $M$ the RAM that holds the source's image words.

Why the encoding premise is there: the verifier never checks that the table encodes a program.
`crates/binary-jolt-verifier/src/stages/memory/image/verify.rs:47`
(`Output::checked_ram_initial_image`) -/
theorem EncodesSource.checkedClaim_eq {I : InstructionSet} {source : CommittedSource I}
    (enc : EncodesSource key table source)
    {output : ImageOutput (committedImageShape key logKRam fits) × CommittedTable
      (StaticShape.ofKey key)}
    (data : output.2 = table)
    (checked : output ∈ imageCarriedOutput (committedImageView key logKRam fits)
      (trueImageClaim (committedImageView key logKRam fits))) :
    output.1.claim =
      mleAt output.1.addressPoint fun k => lift (source.imageWord k.val) output.1.bitPoint :=
  enc.readsImage.checkedClaim_eq (fun row lane => by rw [data]; rfl) checked

end BinaryJoltQed.Piop.Composition.Full.Program
