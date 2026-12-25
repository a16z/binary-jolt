import BinaryJoltQed.Piop.Memory.Read.Defs.Languages
import BinaryJoltQed.Verifier.Stages.Reduce.Chunks

/-!
# The RAM mirror residuals in the rounds of `memory.read`

A RAM address is committed in chunks: at each cycle `j`, RAM chunk `c` of `k_c` bits holds the
vector `e_c[j]` of its `2^{k_c}` digit indicators, and the verifier must know that it is one-hot.
The one-hot mirror identity says so with one polynomial: `e` is one-hot exactly when its
multilinear extension `A` satisfies `A(u) A(1 + u) = target(u)` in the digit variables `u`. The
batched residual `OneHotMirror.batchedResidual` combines these identities over the cycles with
the equality kernel, so all cycles of chunk `c` are one-hot exactly when it is the zero
polynomial. It is multilinear in the cycle variables and has degree at most two in each digit
variable.

After `router.cycles` draws the cycle point `r₃`, the claim is that the residual with its cycle
variables set to `r₃` is the zero polynomial in the digit variables (`RamMirrorRestricted`).
The claim is an identity, not a sum, so it needs no Sum-check of its own: the address rounds of
`memory.read` draw a fresh challenge for every address coordinate, and the digits of RAM chunk
`c` are the address coordinates from `∑_{i < c} k_i` on. Renamed along those rounds, the
residual is a polynomial in the batch's variables of degree at most two in each, so a nonzero
one becomes zero at a round challenge with probability at most `2 / |F|`, within the `3 / |F|`
that each round already charges. The output claim is that the residual vanishes at `r₃` and the
chunk's slice of the address point `a_ram` (`RamMirrorPending`). `reduce.cycles` consumes it:
its mirror member reads the digit point of each RAM chunk from `a_ram`.

The stage carries every RAM chunk, also those of one bit, for which Rust runs no mirror test
(their indicator vector `(1 + b, b)` is one-hot for every committed bit `b`).

## Main definitions

* `readRamChunk`, `readRamChunks`: RAM chunk `j` as a position among the constraint chunks, and
  the list of all of them.
* `readMirrorRound`: the batch round of a digit of a RAM chunk.
* `readMirrorPoly`: the mirror polynomial of a RAM chunk in the variables of the batch rounds.

## Main statements

* `readMirrorPoly_eq_zero_iff`: the mirror polynomials are zero exactly when
  `RamMirrorRestricted` holds.
* `degreeOf_readMirrorPoly_le`: degree at most two in each address round, zero in each cycle
  round.
* `eval_readMirrorPoly`, `readMirrorPoly_eval_eq_zero_iff`: the value at the batch point is the
  residual at `r₃` and the chunk's slice of `a_ram`, so the polynomials vanish there exactly when
  `RamMirrorPending` holds.

## References

* `crates/binary-jolt-verifier/src/stages/reduce/cycles/chunk_mirror.rs::new_shared`
  (lines 50-96): the mirror point of RAM chunk `c` is the slice of `a_ram` from the chunk's
  offset; `crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs` (lines 83-93) reads
  `a_ram` from `memory.read`.
* `crates/binary-jolt-arith/src/mirror.rs::DigitZero::needs_mirror` (lines 32-36): one-bit
  chunks need no mirror test.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open MvPolynomial
open BinaryJoltQed.Protocol
open BinaryJoltQed.Verifier.Transcript (F128)
open BinaryJoltQed.Piop.Memory.Read

variable (config : ReadConfig)

/-- **RAM chunk `j`** as a position in `Layout.constraintChunks`, which lists the bytecode chunks
first. `crates/binary-jolt-arith/src/layout.rs::chunks` -/
def readRamChunk (j : Fin config.widths.ram.length) :
    Fin (Layout.constraintChunks config.widths).length :=
  ⟨config.widths.bytecode.length + j.val, by rw [Batches.length_constraintChunks]; omega⟩

/-- The RAM chunks in layout order, each satisfying `IsRamChunk`. -/
def readRamChunks : List (Fin (Layout.constraintChunks config.widths).length) :=
  List.ofFn (readRamChunk config)

/-- The digits of RAM chunk `j` are address coordinates: `∑_{i < j} k_i + h < a`, since the RAM
widths sum to `a`. -/
theorem readRamDigit_lt (j : Fin config.widths.ram.length)
    (h : Fin ((Layout.constraintChunks config.widths)[readRamChunk config j]).2) :
    (config.widths.ram.take ((readRamChunk config j).val - config.widths.bytecode.length)).sum +
      h.val < config.logKRam := by
  have width : ((Layout.constraintChunks config.widths)[readRamChunk config j]).2 =
      config.widths.ram[j.val] :=
    (congrArg Prod.snd (Verifier.Stages.Reduce.getElem_constraintChunks_ram config.widths
      j.isLt)).trans (Exec.chunkWidth_ramChunk config.widths j)
  have take := List.sum_take_succ config.widths.ram j.val j.isLt
  have total := List.sum_take_add_sum_drop config.widths.ram (j.val + 1)
  have index : (readRamChunk config j).val - config.widths.bytecode.length = j.val :=
    Nat.add_sub_cancel_left _ _
  have digit := h.isLt
  rw [index]
  change _ < config.widths.ram.sum
  omega

/-- **The batch round of digit `h` of RAM chunk `j`**: address round `∑_{i < j} k_i + h`, the
coordinate of `a_ram` that `ramAddressSlice` reads. -/
def readMirrorRound (j : Fin config.widths.ram.length)
    (h : Fin ((Layout.constraintChunks config.widths)[readRamChunk config j]).2) :
    Fin (config.logKRam + config.logT) :=
  Fin.castAdd config.logT ⟨_, readRamDigit_lt config j h⟩

/-- Distinct digits of a chunk lie in distinct rounds. -/
theorem readMirrorRound_injective (j : Fin config.widths.ram.length) :
    Function.Injective (readMirrorRound config j) :=
  fun _ _ h => Fin.ext (Nat.add_left_cancel (congrArg Fin.val h))

/-- **The mirror polynomial of RAM chunk `j`** in the variables of the batch rounds: the batched
mirror residual of the chunk (`OneHotMirror.batchedResidual`) with its cycle variables set to
`r₃`, a polynomial in the chunk's digit variables, renamed along the rounds of those digits
(`readMirrorRound`). -/
def readMirrorPoly (r₃ : Fin config.logT → F128) (bits : ReadBits config)
    (j : Fin config.widths.ram.length) : MvPolynomial (Fin (config.logKRam + config.logT)) F128 :=
  rename (readMirrorRound config j) (bind₁ (Sum.elim (C ∘ r₃) X)
    (OneHotMirror.batchedResidual (mirrorFamily config.widths (readFieldTable bits)
      (readRamChunk config j))))

/-- **The mirror polynomials are zero exactly when the restricted mirror claim holds**: renaming
along the injective `readMirrorRound` keeps a polynomial nonzero. -/
theorem readMirrorPoly_eq_zero_iff (r₃ : Fin config.logT → F128) (bits : ReadBits config) :
    (∀ j, readMirrorPoly config r₃ bits j = 0) ↔
      RamMirrorRestricted config (readRamChunks config) r₃ bits := by
  rw [RamMirrorRestricted, readRamChunks, List.forall_mem_ofFn_iff]
  exact forall_congr' fun j =>
    map_eq_zero_iff _ (rename_injective _ (readMirrorRound_injective config j))

/-- **The mirror polynomial of a RAM chunk has degree at most two in each address round and zero
in each cycle round**: the residual at `r₃` is a sum of mirror residuals with constant
coefficients, each of degree at most two in each digit (`OneHotMirror.degreeOf_mirrorResidual_le`),
and a round outside the chunk's digits does not occur. -/
theorem degreeOf_readMirrorPoly_le (r₃ : Fin config.logT → F128) (bits : ReadBits config)
    (j : Fin config.widths.ram.length) (i : Fin (config.logKRam + config.logT)) :
    (readMirrorPoly config r₃ bits j).degreeOf i ≤ if i.val < config.logKRam then 2 else 0 := by
  by_cases round : ∃ h, readMirrorRound config j h = i
  · obtain ⟨h, rfl⟩ := round
    have address : (readMirrorRound config j h).val < config.logKRam := readRamDigit_lt config j h
    rw [readMirrorPoly, degreeOf_rename_of_injective (readMirrorRound_injective config j)]
    simp only [address, ↓reduceIte]
    simp only [← aeval_eq_bind₁, OneHotMirror.batchedResidual, map_sum, map_mul, aeval_rename,
      Sum.elim_comp_inl, Sum.elim_comp_inr, aeval_X_left_apply, aeval_C_comp_left]
    exact (degreeOf_sum_le h _ _).trans (Finset.sup_le fun _ _ =>
      (degreeOf_C_mul_le _ _ _).trans (OneHotMirror.degreeOf_mirrorResidual_le _ _))
  · refine (Nat.eq_zero_of_not_pos fun pos => ?_).trans_le (Nat.zero_le _)
    obtain ⟨h, _, hh⟩ := mem_vars_rename _ _ (mem_vars_iff_degreeOf_ne_zero.mpr pos.ne')
    exact round ⟨h, hh⟩

/-- **The value of the mirror polynomial at the batch point `r`** is the batched residual of the
chunk at `r₃` and the chunk's slice of the address point `a_ram = r_{0..a−1}`
(`ramAddressSlice`), the value that `RamMirrorPending` names. -/
theorem eval_readMirrorPoly (r₃ : Fin config.logT → F128) (bits : ReadBits config)
    (j : Fin config.widths.ram.length) (r : Fin (config.logKRam + config.logT) → F128) :
    eval r (readMirrorPoly config r₃ bits j) =
      eval (Sum.elim r₃ (ramAddressSlice config (readRamChunk config j)
          fun i => r (Fin.castAdd config.logT i)))
        (OneHotMirror.batchedResidual (mirrorFamily config.widths (readFieldTable bits)
          (readRamChunk config j))) := by
  rw [readMirrorPoly, eval_rename]
  change aeval _ (bind₁ _ _) = aeval _ _
  rw [aeval_bind₁]
  congr 2
  funext s
  cases s with
  | inl cycle => simp
  | inr h => simp [ramAddressSlice, readRamDigit_lt config j h, readMirrorRound]

/-- **The mirror polynomials vanish at the batch point exactly when the pending mirror claim
holds** at `r₃` and the address point `a_ram = r_{0..a−1}`. -/
theorem readMirrorPoly_eval_eq_zero_iff (r₃ : Fin config.logT → F128) (bits : ReadBits config)
    (r : Fin (config.logKRam + config.logT) → F128) :
    (∀ j, eval r (readMirrorPoly config r₃ bits j) = 0) ↔
      RamMirrorPending config (readRamChunks config) r₃ (fun i => r (Fin.castAdd config.logT i))
        bits := by
  rw [RamMirrorPending, readRamChunks, List.forall_mem_ofFn_iff]
  simp only [eval_readMirrorPoly]

end BinaryJoltQed.Piop.Stages
