import BinaryJoltQed.Piop.Stages.Memory.Block
import BinaryJoltQed.Piop.Stages.Memory.ImageCert

/-!
# The link from `memory.read` through `memory.image` to `memory.value` of a committed program

For a committed program the verifier does not hold the image, so `memory.value` cannot compute
the initial memory `ι = M̃₀(a_ram, p)` itself. In characteristic two `ι` is the sum
`RamInitialInput + RamInitialImage` of the input words and the image words read at `(a_ram, p)`
(`initialMemoryAt_eq_input_add_image`), because the two supports are disjoint. The verifier
computes `RamInitialInput` from the statement (`inputMemoryAtMeta`), and `memory.image` between
the two stages has the prover send `RamInitialImage` and reduces it to an opening of the image
face of the static table. `memory.value` then runs at `ι = RamInitialInput + v` for the sent
value `v` (`memoryValueStageAt`).

This file gives the records that link the three stages: the point at which `memory.image` runs
(`imageInputOfRead`), the input of `memory.value` at the sent value (`valueViewOfImage`), and
the claim that `memory.image` carries from `memory.read` to `memory.value`
(`readImageCarried`). The committed tail of the RV64I chain runs the three stages as three
`run` lines of one block (`rv64iCommittedTail`, `Tail/Committed.lean`) with these records.

## Main definitions

* `CommittedMeta.inputWord`, `inputMemoryAtMeta`: the input words of the statement and
  `RamInitialInput(a_ram, p)`, from the committed metadata.
* `imageInputOfRead`, `valueViewOfImage`, `readImageCarried`: the inputs of `memory.image` and
  `memory.value`, and the claim that `memory.image` carries.

## Main statements

* `committedMeta_inputWord`: the input words of the committed metadata are those of the
  statement.
* `initialMemoryAt_eq_input_add_image`: `M̃₀ = RamInitialInput + RamInitialImage`.
* `readImageCarried_iff`, `readImageCarried_true_iff`: the carried claim at a sent value, and at
  the true image value the identities of `memory.read`'s value claims.

## Implementation notes

The image line runs the one script `memoryImage`, whose messages and checks do not depend on the
claim it carries. Soundness and completeness pick that claim from the output `y` of
`memory.read` (`memoryImage_bindScope`, `memoryImage_bindComplete`): it is `readImageCarried`,
the input claims of `memory.value` at the sent value. At the true image value these are the
identities of the value claims of `memory.read` at `M̃₀(a_ram, p)`, for an honest key
(`readImageCarried_true_iff`). `readImageCarried` is irreducible, so that matching a block
against the certificate of `memory.image` does not unfold it.

## References

* `crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` (lines 28-268): `memory.read`
  (lines 42-54), `memory.image` (55-60), `memory.value` with the image value and the input
  evaluation (81-104).
* `crates/binary-jolt-verifier/src/stages/memory/value/verify.rs:187-211`: `memory.value` reads
  the image value of `memory.image` for a committed program.
* `crates/binary-jolt-verifier/src/claims/val_evaluation.rs:251-284`
  (`RamValEvaluationSymbolic::input_expression`): `RamInitialInput + RamInitialImage` is added to
  both RAM claims.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive Interaction OracleComp
open BinaryJoltQed.Protocol
open BinaryJoltQed.Protocol.EvalContext (mleAt)
open BinaryJoltQed.Verifier (Admitted wordCount wordLE)
open BinaryJoltQed.Verifier.Transcript (F128)
open scoped ENNReal Interactive.Choreo.ProtocolNotation

/-! ## The initial memory -/

/-- **The input word at RAM word `k`**, zero outside the input segment, from the committed
metadata: the input word at every RAM word (Rust's `input_words` lists only the nonzero
ones), the word that `Admitted.inputWord` reads from the statement.
`crates/binary-jolt-verifier/src/statement.rs::input_words` -/
def CommittedMeta.inputWord (cm : CommittedMeta) (k : ℕ) : UInt64 :=
  if cm.io.inputIndex ≤ k ∧ k < cm.io.inputIndex + wordCount cm.inputs then
    wordLE cm.inputs (k - cm.io.inputIndex)
  else 0

/-- The committed metadata reads the statement's input words. -/
theorem committedMeta_inputWord (adm : Admitted) (k : ℕ) :
    adm.committedMeta.inputWord k = adm.inputWord k :=
  rfl

/-- **`RamInitialInput(a_ram, p)`**: the input words read at the address point and the bit
point. The verifier computes it from the statement, without the image.
`crates/binary-jolt-verifier/src/public/ram_init.rs::evaluate` -/
def inputMemoryAtMeta (cm : CommittedMeta) (aRam : Fin (Tables.logKRam cm.widths) → F128)
    (p : Fin 6 → F128) : F128 :=
  twoPartValue aRam p fun k i => Tables.wordBit (cm.inputWord k.val).toBitVec i

/-- A bit of an exclusive or is the sum of the bits, in characteristic two. -/
private theorem wordBit_xor_eq_add (a b : BitVec 64) (i : Fin 64) :
    Tables.wordBit (R := F128) (a ^^^ b) i = Tables.wordBit a i + Tables.wordBit b i := by
  simp only [Tables.wordBit, BitVec.getLsbD_xor]
  cases a.getLsbD i <;> cases b.getLsbD i <;>
    simp [Tables.ofBool, CharTwo.add_self_eq_zero]

/-- **The initial memory is the input words plus the image words**:
`M̃₀(a_ram, p) = RamInitialInput(a_ram, p) + RamInitialImage(a_ram, p)`, since each initial word is
the exclusive or of its image and input words (`Admitted.initialRam_xor_inputRam`). -/
theorem initialMemoryAt_eq_input_add_image (admitted : Admitted)
    (aRam : Fin admitted.logKRam → F128) (p : Fin 6 → F128) :
    initialMemoryAt (admitted := admitted) aRam p =
      inputMemoryAtMeta admitted.committedMeta aRam p +
        twoPartValue aRam p fun k i => Tables.wordBit (admitted.imageRam k) i := by
  have word (k : Fin (2 ^ admitted.logKRam)) :
      admitted.pub.initialRam k = admitted.imageRam k ^^^ admitted.inputRam k := by
    rw [← admitted.initialRam_xor_inputRam k, BitVec.xor_assoc, BitVec.xor_self,
      BitVec.xor_zero]
  simp only [initialMemoryAt, inputMemoryAtMeta, twoPartValue, Tables.initialRam, word,
    wordBit_xor_eq_add, mul_add, Finset.sum_add_distrib]
  exact add_comm _ _

/-! ## The records and the claims -/

variable {admitted : Admitted}

/-- **The point of `memory.image`**: the address point `a_ram` and the bit point `p` of the
output of `memory.read`. `crates/binary-jolt-verifier/src/stages/memory/image/verify.rs:76-90` -/
def imageInputOfRead (y : ReadOutput admitted) : ImageInput admitted.committedMeta :=
  ⟨y.aRam, y.p⟩

/-- **The input of `memory.value`**: the value claims of `memory.read` (`valueInputOfRead`)
beside `ι = RamInitialInput(a_ram, p) + v.claim`, with `v.claim` the image value
`RamInitialImage` that the prover sent in `memory.image`. -/
def valueViewOfImage (y : ReadOutput admitted) (v : ImageOutput admitted.committedMeta) :
    ValueInput admitted × F128 :=
  (valueInputOfRead y, inputMemoryAtMeta admitted.committedMeta y.aRam y.p + v.claim)

/-- **The claim that `memory.image` carries**: the input claims of `memory.value` at the image
value `v`, the identities of the value claims of `memory.read` at
`ι = RamInitialInput(a_ram, p) + v`. It is irreducible, so that matching a block against the
certificate of `memory.image` does not unfold it; `readImageCarried_iff` states it. -/
@[irreducible] def readImageCarried {O : OracleBundle} (bitsOf : O.Data → BitTable admitted)
    (y : ReadOutput admitted) : ImageInput admitted.committedMeta → F128 → O.Data → Prop :=
  fun _ v d => ((valueInputOfRead y, inputMemoryAtMeta admitted.committedMeta y.aRam y.p + v),
    bitsOf d) ∈ valueInputLanguageAt admitted

variable {O : OracleBundle} (bitsOf : O.Data → BitTable admitted)

/-- **The carried claim at the value `v`** is the input claims of `memory.value` at
`ι = RamInitialInput(a_ram, p) + v`. -/
theorem readImageCarried_iff (y : ReadOutput admitted) (x : ImageInput admitted.committedMeta)
    (v : F128) (d : O.Data) :
    readImageCarried bitsOf y x v d ↔
      ((valueInputOfRead y, inputMemoryAtMeta admitted.committedMeta y.aRam y.p + v), bitsOf d) ∈
        valueInputLanguageAt admitted := by
  rw [readImageCarried]

/-- **At the true image value the carried claim is the identities of `memory.read`'s value
claims**, for an honest key: the true value is `RamInitialImage` (`trueImageEval_eq_imageRam`),
and `RamInitialInput + RamInitialImage = M̃₀` (`initialMemoryAt_eq_input_add_image`). -/
theorem readImageCarried_true_iff {staticOf : O.Data → StaticTable admitted.committedMeta.shape}
    (encodes : StaticEncodes admitted staticOf) (y : ReadOutput admitted) (d : O.Data) :
    readImageCarried bitsOf y (imageInputOfRead y)
        (trueImageEval _ (staticOf d) (imageInputOfRead y)) d ↔
      (valueInputOfRead y, bitsOf d) ∈ valueInputLanguage admitted := by
  rw [readImageCarried, trueImageEval_eq_imageRam encodes]
  erw [← initialMemoryAt_eq_input_add_image]
  exact Iff.rfl

end BinaryJoltQed.Piop.Stages
