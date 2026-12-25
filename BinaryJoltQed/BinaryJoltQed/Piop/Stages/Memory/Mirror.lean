import BinaryJoltQed.Piop.Memory.Read.Proofs.Mirrors

/-!
# The RAM mirror residuals in the rounds of `memory.read`

A RAM address is committed in chunks: at each cycle `j`, RAM chunk `c` of `k_c` bits holds the
vector `e_c[j]` of its `2^{k_c}` digit indicators, and the verifier must know that it is one-hot.
The one-hot mirror identity says so with one polynomial: `e` is one-hot exactly when its multilinear
extension `A` satisfies `A(u) A(1 + u) = target(u)` in the digit variables `u`, where
`target(u) = ∏_h u_h (1 + u_h)` (`OneHotMirror.target`). The batched residual
`OneHotMirror.batchedResidual` combines these identities over the cycles with the equality kernel,
so all cycles of chunk `c` are one-hot exactly when it is the zero polynomial. It is multilinear in
the cycle variables and has degree at most two in each digit variable. A one-bit chunk needs no
test: its indicator vector `(1 + b, b)` is one-hot for every committed bit `b`. The claim covers
exactly the other RAM chunks (`readRamChunks`), which Rust tests.

After `router.cycles` draws the cycle point `r₃`, the claim is that the residual with its cycle
variables set to `r₃` is the zero polynomial in the digit variables (`RamMirrorRestricted`). The
claim is an identity, not a sum, so it needs no Sum-check of its own: the address rounds of
`memory.read` draw a fresh challenge for every address coordinate, and the digits of RAM chunk `c`
are the address coordinates from `o_c` on, where `o_c` is the offset of `c` in `a_ram`: the total
width of the RAM chunks before `c` (bytecode chunks do not count). Renamed along those rounds, the
residual is a polynomial in the batch's variables of degree at most two in each, so a nonzero one
becomes zero at a round challenge with probability at most `2 / |F|`, within the `3 / |F|` that each
round already charges. The output claim is that the residual vanishes at `r₃` and the chunk's slice
`a_c` of the address point `a_ram` (`RamMirrorPending`).

Rust tests the identity in `reduce.cycles`: its member `ChunkMirror` sums
`eq(r₃, j) Chunk_c(a_c, j) Chunk_c(1 + a_c, j)` over the cycles `j`, with a coefficient `μ_c` for
each tested chunk, against `∑_c μ_c ∏_h a_{c,h} (1 + a_{c,h})`. Its claim for chunk `c` is the
pending claim. Here the stage `reduce.cycles` consumes it as the field `mirror` of
`CycleInputClaims` (`Stages/Cycles/Reduce.lean`, read through `mirrorSum_eq_iff`).

## Main definitions

* `readRamChunks`: the RAM chunks that Rust tests, as positions among the constraint chunks.
* `readMirrorRound`: the batch round of a digit of such a chunk.
* `readMirrorPoly`: the mirror polynomial of such a chunk in the variables of the batch rounds.

## Main statements

* `readMirrorPoly_eq_zero_iff`: the mirror polynomials are zero exactly when
  `RamMirrorRestricted` holds.
* `degreeOf_readMirrorPoly_le`: degree at most two in each address round, zero in each cycle
  round.
* `eval_readMirrorPoly`, `readMirrorPoly_eval_eq_zero_iff`: the value at the batch point is the
  residual at `r₃` and the chunk's slice of `a_ram`, so the polynomials vanish there exactly when
  `RamMirrorPending` holds.

## References

* `crates/binary-jolt-arith/src/layout.rs::Layout::certified_chunks` (lines 699-706): the chunks
  that need a mirror test (`crates/binary-jolt-arith/src/mirror.rs::DigitZero::needs_mirror`,
  lines 34-36), with their offsets.
* `crates/binary-jolt-verifier/src/stages/reduce/cycles/chunk_mirror.rs::ChunkMirror`: the test;
  `ChunkMirror::new_shared` (lines 50-95) slices the point of RAM chunk `c` from `a_ram` at the
  chunk's offset, and `ChunkMirror::mirror_input` (lines 110-127) is the right-hand side.
* `crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs::from_upstream` (lines 83-90):
  `reduce.cycles` reads `a_ram` from `memory.read`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open MvPolynomial
open BinaryJoltQed.Protocol
open BinaryJoltQed.Verifier.Transcript (F128)
open BinaryJoltQed.Piop.Memory.Read

variable (config : ReadConfig)

/-- **The RAM chunks that Rust tests**, as positions in `Layout.constraintChunks`, in layout
order: the RAM chunks (`IsRamChunk`) among the chunks whose digit has more than one bit
(`Protocol.certifiedIndices`), the selection of `Reduce.Cycles.certifiedMirrorSet`.
`crates/binary-jolt-arith/src/layout.rs::Layout::certified_chunks` (lines 699-706) -/
def readRamChunks : List (Fin (Layout.constraintChunks config.widths).length) :=
  (certifiedIndices (Layout.constraintChunks config.widths)).filter fun c =>
    decide (config.widths.bytecode.length ≤ c.val ∧
      c.val < config.widths.bytecode.length + config.widths.ram.length)

/-- Each chunk of `readRamChunks` is a RAM chunk. -/
theorem isRamChunk_of_mem_readRamChunks {c : Fin (Layout.constraintChunks config.widths).length}
    (h : c ∈ readRamChunks config) : IsRamChunk config c := by
  have ram := of_decide_eq_true (List.mem_filter.mp h).2
  exact ram

/-- **The batch round of digit `h` of RAM chunk `c`**: address round `o_c + h`, where the offset
`o_c` is the total width of the RAM chunks before `c` (bytecode chunks do not count). It is the
coordinate of `a_ram` that `ramAddressSlice` reads, below `a` by `ram_digit_lt`, and the start
that `crates/binary-jolt-verifier/src/stages/reduce/cycles/chunk_mirror.rs::ChunkMirror::new_shared`
takes (lines 71-73). -/
def readMirrorRound (c : {c // c ∈ readRamChunks config})
    (h : Fin ((Layout.constraintChunks config.widths)[c.val]).2) :
    Fin (config.logKRam + config.logT) :=
  Fin.castAdd config.logT ⟨_, ram_digit_lt rfl c.val (isRamChunk_of_mem_readRamChunks config c.2) h⟩

/-- Distinct digits of a chunk lie in distinct rounds. -/
theorem readMirrorRound_injective (c : {c // c ∈ readRamChunks config}) :
    Function.Injective (readMirrorRound config c) :=
  fun _ _ h => Fin.ext (Nat.add_left_cancel (congrArg Fin.val h))

/-- **The mirror polynomial of RAM chunk `c`** in the variables of the batch rounds: the batched
mirror residual of the chunk (`OneHotMirror.batchedResidual`) with its cycle variables set to
`r₃`, a polynomial in the chunk's digit variables, renamed along the rounds of those digits
(`readMirrorRound`). -/
def readMirrorPoly (r₃ : Fin config.logT → F128) (bits : ReadBits config)
    (c : {c // c ∈ readRamChunks config}) :
    MvPolynomial (Fin (config.logKRam + config.logT)) F128 :=
  rename (readMirrorRound config c) (bind₁ (Sum.elim (C ∘ r₃) X)
    (OneHotMirror.batchedResidual (mirrorFamily config.widths (readFieldTable bits) c.val)))

/-- **The mirror polynomials are zero exactly when the restricted mirror claim holds**: renaming
along the injective `readMirrorRound` keeps a polynomial nonzero. -/
theorem readMirrorPoly_eq_zero_iff (r₃ : Fin config.logT → F128) (bits : ReadBits config) :
    (∀ c, readMirrorPoly config r₃ bits c = 0) ↔
      RamMirrorRestricted config (readRamChunks config) r₃ bits := by
  rw [RamMirrorRestricted, Subtype.forall]
  exact forall₂_congr fun c h =>
    map_eq_zero_iff _ (rename_injective _ (readMirrorRound_injective config ⟨c, h⟩))

/-- **The mirror polynomial of a RAM chunk has degree at most two in each address round and zero
in each cycle round**: the residual at `r₃` has degree at most two in each digit
(`degreeOf_fixedMirror`), and a round outside the chunk's digits does not occur. -/
theorem degreeOf_readMirrorPoly_le (r₃ : Fin config.logT → F128) (bits : ReadBits config)
    (c : {c // c ∈ readRamChunks config}) (i : Fin (config.logKRam + config.logT)) :
    (readMirrorPoly config r₃ bits c).degreeOf i ≤ if i.val < config.logKRam then 2 else 0 := by
  by_cases round : ∃ h, readMirrorRound config c h = i
  · obtain ⟨h, rfl⟩ := round
    have address : (readMirrorRound config c h).val < config.logKRam :=
      ram_digit_lt rfl c.val (isRamChunk_of_mem_readRamChunks config c.2) h
    rw [readMirrorPoly, degreeOf_rename_of_injective (readMirrorRound_injective config c)]
    simp only [address, ↓reduceIte]
    exact degreeOf_fixedMirror _ _ _
  · refine (Nat.eq_zero_of_not_pos fun pos => ?_).trans_le (Nat.zero_le _)
    obtain ⟨h, _, hh⟩ := mem_vars_rename _ _ (mem_vars_iff_degreeOf_ne_zero.mpr pos.ne')
    exact round ⟨h, hh⟩

/-- **The value of the mirror polynomial at the batch point `r`** is the batched residual of the
chunk at `r₃` and the chunk's slice of the address point `a_ram = r_{0..a−1}`
(`ramAddressSlice`), the value that `RamMirrorPending` names. -/
theorem eval_readMirrorPoly (r₃ : Fin config.logT → F128) (bits : ReadBits config)
    (c : {c // c ∈ readRamChunks config}) (r : Fin (config.logKRam + config.logT) → F128) :
    eval r (readMirrorPoly config r₃ bits c) =
      eval (Sum.elim r₃ (ramAddressSlice config c.val fun i => r (Fin.castAdd config.logT i)))
        (OneHotMirror.batchedResidual
          (mirrorFamily config.widths (readFieldTable bits) c.val)) := by
  rw [readMirrorPoly, eval_rename, eval_fixedMirror]
  congr 2
  funext s
  cases s with
  | inl cycle => rfl
  | inr h => simp [ramAddressSlice, readMirrorRound,
      ram_digit_lt rfl c.val (isRamChunk_of_mem_readRamChunks config c.2) h]

/-- **The mirror polynomials vanish at the batch point exactly when the pending mirror claim
holds** at `r₃` and the address point `a_ram = r_{0..a−1}`. -/
theorem readMirrorPoly_eval_eq_zero_iff (r₃ : Fin config.logT → F128) (bits : ReadBits config)
    (r : Fin (config.logKRam + config.logT) → F128) :
    (∀ c, eval r (readMirrorPoly config r₃ bits c) = 0) ↔
      RamMirrorPending config (readRamChunks config) r₃ (fun i => r (Fin.castAdd config.logT i))
        bits := by
  rw [RamMirrorPending, Subtype.forall]
  simp only [eval_readMirrorPoly]

end BinaryJoltQed.Piop.Stages
