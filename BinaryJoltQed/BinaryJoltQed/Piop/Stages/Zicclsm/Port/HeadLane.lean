import BinaryJoltQed.Piop.Stages.Zicclsm.Port.HeadPaths

/-!
# The head read of a straddle record at a lane point

A port point of the two-word straddle port has the RAM coordinates $a_{\mathrm{ram}}$ and one lane
coordinate $\lambda$, which selects the word. The verifier binds each head factor at the
multilinear extension in $\lambda$ of its two per-word factors, $(1 + \lambda) f_0 + \lambda f_1$,
and only the low base digit's factor depends on the word. The head read, the sum over the carry
paths of the products of these factors, is then the multilinear extension in $\lambda$ of
$\ell \mapsto \mathrm{eq}(a_{\mathrm{ram}}, A + \ell)$, with the word that carries out of the
pointer weighted zero.

## Main definitions

* `StraddlePointer.AffineRead.laneExtension`: the read $(1 + \lambda) r_0 + \lambda r_1$.
* `StraddlePointer.headFactorLaneRead`: a head factor at the lane coordinate $\lambda$.

## Main statements

* `StraddlePointer.headFactorLaneRead_apply_lane`: at a Boolean $\lambda$ the lane read is the
  per-word head factor.
* `StraddlePointer.headFactorRead_lane_of_ne_zero`: a factor above the low digit does not read
  the word.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open scoped BigOperators
open BinaryJoltQed.Verifier.Transcript (F128)

namespace StraddlePointer

section Lane

/-- **The lane extension of two affine reads**: the weights and constants
$(1 + \lambda) r_0 + \lambda r_1$, the multilinear extension in one coordinate of the reads at
$\lambda = 0$ and $\lambda = 1$. Rust forms it from the lane equality table
$(1 + \lambda, \lambda)$ for the low digit of a port pointer.
`crates/binary-jolt-verifier/src/stages/link/pointer/shifted.rs:166-200`
(`PointerFactorPlan::bind_with_tables`) -/
def AffineRead.laneExtension (lam : F128) (read₀ read₁ : AffineRead) : AffineRead where
  weight digit value := (1 + lam) * read₀.weight digit value + lam * read₁.weight digit value
  constant := (1 + lam) * read₀.constant + lam * read₁.constant

variable (bit : StraddleSegment → ℕ → ℕ → Bool) (block : ℕ → ℕ → StraddleSegment)
  {widths : List ℕ}

/-- **The lane extension reads the lane extension of the values**, on every record: an affine
read is linear in its weights and constant. -/
theorem AffineRead.laneExtension_apply (lam : F128) (read₀ read₁ : AffineRead) :
    (read₀.laneExtension lam read₁).apply bit block widths =
      (1 + lam) * read₀.apply bit block widths + lam * read₁.apply bit block widths := by
  have hcell : ∀ digit, digitCellSum bit block digit (widths.getD digit 0)
      ((read₀.laneExtension lam read₁).weight digit) =
      (1 + lam) * digitCellSum bit block digit (widths.getD digit 0) (read₀.weight digit) +
        lam * digitCellSum bit block digit (widths.getD digit 0) (read₁.weight digit) := by
    intro digit
    simp only [digitCellSum, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun logBlock _ => Finset.sum_congr rfl fun h _ => ?_
    split_ifs
    · rfl
    · rw [mul_zero, mul_zero, add_zero]
  simp only [AffineRead.apply, hcell, Finset.sum_add_distrib, ← Finset.mul_sum]
  change (1 + lam) * read₀.constant + lam * read₁.constant + _ = _
  ring

/-- **Factor `chunk` of carry path `term` at the lane coordinate $\lambda$**: the lane extension
of the factors of the two words. Only the low digit's factor depends on the word.
`crates/binary-jolt-verifier/src/stages/link/pointer/shifted.rs:176-200` -/
def headFactorLaneRead {n : ℕ} (address : Fin n → F128) (widths : List ℕ) (term chunk : ℕ)
    (lam : F128) : AffineRead :=
  (headFactorRead address widths term chunk 0).laneExtension lam
    (headFactorRead address widths term chunk 1)

/-- **At a Boolean lane coordinate the lane read is the factor of that word**, on every record:
$(1 + 0) f_0 + 0 \cdot f_1 = f_0$ and $(1 + 1) f_0 + f_1 = f_1$ in characteristic two. -/
theorem headFactorLaneRead_apply_lane {n : ℕ} (address : Fin n → F128) (term chunk : ℕ)
    (lane : Fin 2) :
    (headFactorLaneRead address widths term chunk (lane.val : F128)).apply bit block widths =
      (headFactorRead address widths term chunk lane).apply bit block widths := by
  rw [headFactorLaneRead, AffineRead.laneExtension_apply]
  rcases (by omega : lane.val = 0 ∨ lane.val = 1) with hl | hl
  · have hl' : lane = 0 := Fin.ext hl
    rw [hl, hl', Nat.cast_zero, add_zero, one_mul, zero_mul, add_zero]
  · have hl' : lane = 1 := Fin.ext hl
    rw [hl, hl', Nat.cast_one, CharTwo.add_self_eq_zero, zero_mul, zero_add, one_mul]

/-- A head factor above the low digit does not read the word. -/
theorem headFactorRead_lane_of_ne_zero {n : ℕ} (address : Fin n → F128) (term : ℕ) {chunk : ℕ}
    (hchunk : chunk ≠ 0) (lane lane' : Fin 2) :
    headFactorRead address widths term chunk lane =
      headFactorRead address widths term chunk lane' := by
  simp only [headFactorRead, headShift, hchunk, ↓reduceIte, add_zero]

end Lane

end StraddlePointer

end BinaryJoltQed.Piop.Stages
