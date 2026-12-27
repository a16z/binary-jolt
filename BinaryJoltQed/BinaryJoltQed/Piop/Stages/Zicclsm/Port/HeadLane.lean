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
* `StraddlePointer.headRead`: the head read of a pointer at the port point
  $(a_{\mathrm{ram}}, \lambda)$.

## Main statements

* `StraddlePointer.headFactorLaneRead_apply_lane`: at a Boolean $\lambda$ the lane read is the
  per-word head factor.
* `StraddlePointer.headFactorRead_lane_of_ne_zero`: a factor above the low digit does not read
  the word.
* `StraddlePointer.headRead_eq_lanes`: the head read is $(1 + \lambda)$ times its word-0 value plus
  $\lambda$ times its word-1 value, on every record.
* `StraddlePointer.headRead_apply`: on one-hot base digits the head read is
  $(1 + \lambda)\,\mathrm{eq}(a_{\mathrm{ram}}, A) + \lambda\,\mathrm{eq}(a_{\mathrm{ram}}, A + 1)$,
  the second term dropped when $A + 1$ overflows.
* `StraddlePointer.headRead_decodedRows`: the same for the base word of a decoded straddle record.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open scoped BigOperators
open BinaryJoltQed.Verifier.Transcript (F128)
open BinaryJoltQed.Protocol.EvalContext (eqAt)
open Interactive (OracleBundle)
open BinaryJoltQed.Piop.Straddle (Family)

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

section Read

variable (bit : StraddleSegment → ℕ → ℕ → Bool) (block : ℕ → ℕ → StraddleSegment)
  {widths : List ℕ} {n : ℕ} (address : Fin n → F128) (lam : F128)

/-- **The head read of a pointer at the port point $(a_{\mathrm{ram}}, \lambda)$**: the products of
the lane head factors along each carry path, summed over the paths, one per base digit where the
carry of the word stops. This is the value the head columns of a port point contribute.
`crates/binary-jolt-verifier/src/stages/link/pointer/shifted.rs::PointerFactorPlan::flat_products`
(lines 381-386), `crates/binary-jolt-verifier/src/stages/reduce/ports/reads.rs:108-109` -/
def headRead (address : Fin n → F128) (widths : List ℕ) (lam : F128)
    (bit : StraddleSegment → ℕ → ℕ → Bool) (block : ℕ → ℕ → StraddleSegment) : F128 :=
  ∑ term ∈ Finset.range widths.length, ∏ chunk ∈ Finset.range widths.length,
    (headFactorLaneRead address widths term chunk lam).apply bit block widths

/-- The per-word head read: the products of the head factors of word `lane` along the carry
paths, summed over the paths. -/
def headWordRead (address : Fin n → F128) (widths : List ℕ) (lane : Fin 2)
    (bit : StraddleSegment → ℕ → ℕ → Bool) (block : ℕ → ℕ → StraddleSegment) : F128 :=
  ∑ term ∈ Finset.range widths.length, ∏ chunk ∈ Finset.range widths.length,
    (headFactorRead address widths term chunk lane).apply bit block widths

/-- **The head read is multilinear in the lane coordinate**, on every record: only the low digit's
factor depends on $\lambda$, and it does so as $(1 + \lambda) f_0 + \lambda f_1$. -/
theorem headRead_eq_lanes (hlen : 0 < widths.length) :
    headRead address widths lam bit block =
      (1 + lam) * headWordRead address widths 0 bit block +
        lam * headWordRead address widths 1 bit block := by
  obtain ⟨m, hm⟩ : ∃ m, widths.length = m + 1 := ⟨widths.length - 1, by omega⟩
  have hhigh : ∀ term k lane, (headFactorRead address widths term (k + 1) lane).apply bit block
      widths = (headFactorRead address widths term (k + 1) 0).apply bit block widths :=
    fun term k lane => by rw [headFactorRead_lane_of_ne_zero address term (Nat.succ_ne_zero k)]
  have hlane : ∀ term k, (headFactorLaneRead address widths term (k + 1) lam).apply bit block
      widths = (headFactorRead address widths term (k + 1) 0).apply bit block widths :=
    fun term k => by
      rw [headFactorLaneRead, AffineRead.laneExtension_apply, hhigh term k 1]
      rw [← add_mul, add_assoc, CharTwo.add_self_eq_zero, add_zero, one_mul]
  simp only [headRead, headWordRead, hm, Finset.prod_range_succ', hlane, Finset.mul_sum,
    ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun term _ => ?_
  rw [Finset.prod_congr rfl fun k _ => hhigh term k 1, headFactorLaneRead,
    AffineRead.laneExtension_apply]
  ring

/-- **The head read of one-hot base digits** at the port point $(a_{\mathrm{ram}}, \lambda)$ is
$(1 + \lambda)\,\mathrm{eq}(a_{\mathrm{ram}}, A) + \lambda\,\mathrm{eq}(a_{\mathrm{ram}}, A + 1)$,
with the second term zero when $A + 1$ overflows the pointer: the lane extension of the
equality weights of the two words $A$ and $A + 1$ of the port. -/
theorem headRead_apply (hn : widths.sum = n) (hlen : 0 < widths.length)
    (h : PointerOneHot bit block widths) :
    headRead address widths lam bit block =
      (1 + lam) * eqAt address (straddlePointer bit block widths) +
        lam * if straddlePointer bit block widths + 1 < 2 ^ n then
          eqAt address (straddlePointer bit block widths + 1) else 0 := by
  have hA := straddlePointer_lt bit block h
  rw [hn] at hA
  rw [headRead_eq_lanes bit block address lam hlen, headWordRead, headWordRead,
    headPaths_apply bit block address 0 hn hlen h, headPaths_apply bit block address 1 hn hlen h]
  simp only [Fin.val_zero, add_zero, hA, ↓reduceIte, Fin.val_one]

end Read

section Rows

variable (placement : ZicclsmPlacement) (ranks : Family → ℕ) (logKRam : ℕ) {logT : ℕ}
  {O : OracleBundle} (view : SizedTable logT O) (d : O.Data)

/-- **The head read of a decoded straddle record** at the port point $(a_{\mathrm{ram}}, \lambda)$:
on rank `g` of `family` with one-hot pointers and a RAM of $2^k$ words, $k \ge 1$, the base
pointer's head read is the lane extension of the equality weights at the decoded base word $A$
and at $A + 1$, the latter dropped when $A$ is the last word. -/
theorem headRead_decodedRows (aRam : Fin logKRam → F128) (lam : F128) {family : Family} {g : ℕ}
    (hk : 0 < logKRam) (h : DecodedOneHot placement ranks logKRam view d family g) :
    headRead aRam (straddleDigitWidths logKRam) lam
        (straddleRecordBit placement ranks logKRam view d family g) .base =
      let baseWord := (decodedRows placement ranks logKRam view d family g).baseWord
      (1 + lam) * eqAt aRam baseWord +
        lam * if baseWord + 1 < 2 ^ logKRam then eqAt aRam (baseWord + 1) else 0 := by
  have hlen : 0 < (straddleDigitWidths logKRam).length := by
    simp only [straddleDigitWidths, Protocol.Layout.balancedWidths, List.length_map,
      List.length_range]
    omega
  exact headRead_apply _ _ aRam lam (straddleDigitWidths_sum logKRam) hlen h.2

end Rows

end StraddlePointer

end BinaryJoltQed.Piop.Stages
