import BinaryJoltQed.Piop.Binary.Proofs.MirrorDigit

/-!
# One-hot base digits from the mirror check

The `OneHot` and `PortOneHot` members of a straddle port carry the mirror certificates of the
cycle and base pointers: for each certified chunk, the product of the direct read $D$ and the
mirrored read $\bar D$ of the digit, minus the public target $\prod_h u_h (1 + u_h)$, at the
point $u$ of the chunk's coordinates
(`crates/binary-jolt-verifier/src/stages/link/pointer.rs:345-371`, the reads and the target at
lines 495-526).

A check at one point does not make a digit one-hot. The digit of width two whose values $0$ and
$2$ are both set passes it at every point whose first coordinate is $0$
(`mirrorCounterDigit_mirror_holds`), and a digit that is not one-hot passes it on the zeros of
its residual, at most $2w q^{w-1}$ of the $q^w$ points but not none
(`Binary.card_mirrorHolds_le`). The tail's input claims fix the router data and quantify over
the port points, so they give the check at every point only for a digit whose coordinates the
port points range over.

## Main statements

* `mirrorCounterDigit_mirror_holds`: a digit with two set values that passes the mirror check
  at a point.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open MvPolynomial
open BinaryJoltQed.Piop.Binary
open BinaryJoltQed.Verifier.Transcript (F128)
open Integer (cubeWeight)

/-! ## A check at one point does not make a digit one-hot -/

/-- **A digit of width two with two set values**: the stored indicators of values $0$ and $2$
are one, the others zero. -/
def mirrorCounterDigit : Fin (2 ^ 2) → F128 :=
  fun value => if value.val = 0 ∨ value.val = 2 then 1 else 0

/-- The digit `mirrorCounterDigit` is not the indicator of any value. -/
theorem mirrorCounterDigit_not_oneHot :
    ¬ ∃ value < 2 ^ 2, ∀ entry,
      mirrorCounterDigit entry = if entry.val = value then 1 else 0 := by
  rintro ⟨value, -, h⟩
  have h0 := (h 0).symm.trans (ite_eq_left (Or.inl rfl))
  have h2 := (h ⟨2, by decide⟩).symm.trans (ite_eq_left (Or.inr rfl))
  rcases eq_or_ne (0 : Fin (2 ^ 2)).val value with hv | hv
  · rw [ite_eq_right fun e => absurd (e.trans hv.symm) (by decide)] at h2
    exact zero_ne_one h2
  · rw [ite_eq_right hv] at h0
    exact zero_ne_one h0

/-- The equality weight of an odd index vanishes at a point whose first coordinate is zero. -/
theorem cubeWeight_odd_eq_zero {width : ℕ} (point : Fin (width + 1) → F128) (h0 : point 0 = 0)
    {index : ℕ} (hodd : index % 2 = 1) : cubeWeight point index = 0 :=
  Finset.prod_eq_zero (Finset.mem_univ 0) (by
    rw [ite_eq_left (by rw [Fin.val_zero, Nat.testBit_zero, hodd]; rfl), h0])

/-- **The digit `mirrorCounterDigit` passes the mirror check at every point with first coordinate
zero**: there the mirrored read $\bar D$ and the target are both zero, since each set value
$v \in \{0, 2\}$ has odd reflection $v \oplus 3$. So the mirror check at one point, which is
what a member's claim at one router data and one port point gives, does not make a digit
one-hot. -/
theorem mirrorCounterDigit_mirror_holds (point : Fin 2 → F128) (h0 : point 0 = 0) :
    storedRead (cubeWeight point) mirrorCounterDigit *
        storedRead (fun value => cubeWeight point (value ^^^ (2 ^ 2 - 1))) mirrorCounterDigit =
      Protocol.mirrorTarget point := by
  have hMirror : storedRead (fun value => cubeWeight point (value ^^^ (2 ^ 2 - 1)))
      mirrorCounterDigit = 0 := by
    refine Finset.sum_eq_zero fun value _ => ?_
    unfold mirrorCounterDigit
    split_ifs with hv
    · rcases hv with hv | hv <;>
        (rw [hv]; beta_reduce; rw [cubeWeight_odd_eq_zero point h0 (by decide), zero_mul])
    · exact mul_zero _
  rw [hMirror, mul_zero, Protocol.mirrorTarget, Fin.prod_univ_two, h0, zero_mul, zero_mul]

end BinaryJoltQed.Piop.Stages
