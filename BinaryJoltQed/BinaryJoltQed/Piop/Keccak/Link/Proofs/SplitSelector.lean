import BinaryJoltQed.Piop.Keccak.Link.Proofs.BoundaryAffine
import BinaryJoltQed.Piop.Keccak.Link.Proofs.NativeRun
import BinaryJoltQed.Piop.Keccak.Proofs.Claim
import BinaryJoltQed.Piop.Keccak.Proofs.Sumcheck

/-!
# The two selector events of the split check

The split check of a boundary opening fixes the input target only when the opening's segment
selector $s$ is not 1 (`CheckedSplit.middle_input_eq_opened`). There is one selector per
boundary opening. This module names each and bounds the event $s = 1$.

Each selector is the last coordinate of a slot point of the GKR tail. The middle selector is
coordinate 5 of the middle slot point. The input selector is coordinate 5 of the input slot
point. Rust draws each coordinate of these points as one uniform element of the whole field, in
a slot sumcheck round. The event $s = 1$ is the root of the degree-1 polynomial $s - 1$. So it
has probability at most $1/|\mathbb{F}|$ for each opening.

Which ledger row charges it: none. The ledger charges each slot round at loss 2, the error of
its degree-2 sumcheck round (`keccakTailEvents`). The split check is `keccakFinishEvents`, an
absorb and a check without a row. Neither covers the two selector events.

## Main statements

* `uniformProb_coord_eq_one`: one coordinate of a uniform point is 1 with probability at most
  $1/|\mathbb{F}|$.
* `inputSelector_eq`, `middleSelector_eq`: the selectors are coordinate 5 of the slot points.
* `inputSelector_event`, `middleSelector_event`: each selector is 1 with probability at most
  $1/|\mathbb{F}|$.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Keccak.Link

open Ledger.Full (KeccakShape)
open Verifier.Transcript (F128)
open Piop.Keccak (Params verifyTail verifyMiddle wordClaim wordTail OutputClaim HeadChallenges
  Claim Claims TailMessages TailChallenges uniformProb)
open scoped ENNReal

/-- **One coordinate of a uniform point is 1 with probability at most $1/|\mathbb{F}|$.** The
event is the root of $x_k - 1$, a polynomial of degree 1 in the coordinate. -/
theorem uniformProb_coord_eq_one {n : ℕ} (k : Fin n) :
    uniformProb (Finset.univ : Finset (Fin n → F128)) (fun x => x k = 1) ≤
      1 / (Fintype.card F128 : ℝ≥0∞) := by
  classical
  rw [← Fintype.piFinset_univ]
  refine Piop.Keccak.uniformProb_update Finset.univ k fun x => ?_
  simp only [Function.update_self]
  have bound := Piop.Keccak.uniformProb_roots_le (Finset.univ : Finset F128) (fun y => y = 1)
    (Polynomial.X - Polynomial.C 1) (Polynomial.X_sub_C_ne_zero 1)
    (Polynomial.natDegree_X_sub_C (1 : F128)).le fun y hy => by simp [hy]
  simpa only [Nat.cast_one, Finset.card_univ] using bound

/-- The GKR's slot point has a coordinate 5. -/
theorem five_lt_slotLog (keccak : KeccakShape) : 5 < (gkrShape keccak).slotLog := by
  rw [gkrShape_slotLog]
  norm_num

/-- The GKR's middle slot point has a coordinate 5: depth 12 gives two segments. -/
theorem five_lt_middleRoundCount (keccak : KeccakShape) :
    5 < (gkrShape keccak).middleRoundCount := by
  have h := five_lt_slotLog keccak
  simp only [Piop.Keccak.Shape.middleRoundCount, gkrShape_segments]
  simpa using h

private theorem append3_mid {α : Type} {a b c : ℕ} (u : Fin a → α) (v : Fin b → α)
    (w : Fin c → α) (l : Fin b) (h : a + l.val < a + b + c) :
    Fin.append (Fin.append u v) w ⟨a + l.val, h⟩ = v l :=
  (Fin.append_left (Fin.append u v) w (Fin.natAdd a l)).trans (Fin.append_right u v l)

/-- **The middle opening of a successful tail, with its slot point.** With more than one
segment, it is the word claim at the instance point and the middle slot challenge.
`crates/binary-jolt-keccak-gkr/src/verify.rs:514`, `verify_tail_inner` -/
theorem verifyTail_middle_slot {F : Type} [Field F] [DecidableEq F] (params : Params F)
    {shape : Piop.Keccak.Shape} (segments : 1 < shape.segments) (output : OutputClaim shape F)
    (head : HeadChallenges shape F) (committed : F) (claim : Claim shape F)
    (messages : TailMessages shape F) (challenges : TailChallenges shape F)
    {claims : Claims shape F}
    (h : verifyTail params output head committed claim messages challenges = some claims)
    {m : Piop.Keccak.Opening F (shape.nLog + shape.slotLog + 6)} (hm : claims.middle = some m) :
    ∃ word, m = wordClaim params.wordBasis (Fin.append output.point fun i =>
      challenges.1 ⟨i.val, by
        simp [Piop.Keccak.Shape.middleRoundCount, segments]⟩) word := by
  obtain ⟨middle, low, slot, rho⟩ := challenges
  dsimp only [verifyTail] at h
  cases hv : verifyMiddle params output head committed messages middle with
  | none => simp [hv] at h
  | some mo =>
    simp only [hv] at h
    split at h
    · cases h
      dsimp only at hm
      subst hm
      simp only [verifyMiddle, segments, dite_true] at hv
      split_ifs at hv
      exact ⟨_, (Option.some.inj (Option.some.inj hv)).symm⟩
    · contradiction

variable {keccak : KeccakShape} {params : Params F128}

/-- **The input selector is coordinate 5 of the input slot challenge.**
`crates/binary-jolt-verifier/src/stages/link/keccak.rs:380`, `Routing::finish` -/
theorem inputSelector_eq (run : NativeTail keccak params) :
    openingSelector keccak (boundaryPoint run.claims.inputs) =
      run.challenges.2.2.1 ⟨5, five_lt_slotLog keccak⟩ := by
  simp only [openingSelector, boundaryPoint, verifyTail_inputs params _ _ _ _ _ _ run.accepts]
  exact append3_mid _ _ _ ⟨5, five_lt_slotLog keccak⟩ _

/-- **The middle selector is coordinate 5 of the middle slot challenge.**
`crates/binary-jolt-verifier/src/stages/link/keccak.rs:380`, `Routing::finish` -/
theorem middleSelector_eq (run : NativeTail keccak params) (split : CheckedSplit keccak run.claims) :
    openingSelector keccak (boundaryPoint split.middle) =
      run.challenges.1 ⟨5, five_lt_middleRoundCount keccak⟩ := by
  have segments : 1 < (gkrShape keccak).segments := by rw [gkrShape_segments]; norm_num
  obtain ⟨word, hm⟩ := verifyTail_middle_slot params segments _ _ _ _ _ _ run.accepts
    split.middle_eq
  simp only [openingSelector, boundaryPoint, hm, wordClaim]
  exact append3_mid _ _ _ ⟨5, five_lt_slotLog keccak⟩ _

/-- **The input selector is 1 with probability at most $1/|\mathbb{F}|$**, over the uniform
input slot challenge. No ledger row charges this event.
`crates/binary-jolt-keccak-gkr/src/transcript.rs:133`, `Transcript::sumcheck_round` -/
theorem inputSelector_event (keccak : KeccakShape) :
    uniformProb (Finset.univ : Finset (Fin (gkrShape keccak).slotLog → F128))
        (fun slot => slot ⟨5, five_lt_slotLog keccak⟩ = 1) ≤
      1 / (Fintype.card F128 : ℝ≥0∞) :=
  uniformProb_coord_eq_one _

/-- **The middle selector is 1 with probability at most $1/|\mathbb{F}|$**, over the uniform
middle slot challenge. No ledger row charges this event.
`crates/binary-jolt-keccak-gkr/src/transcript.rs:133`, `Transcript::sumcheck_round` -/
theorem middleSelector_event (keccak : KeccakShape) :
    uniformProb (Finset.univ : Finset (Fin (gkrShape keccak).middleRoundCount → F128))
        (fun slot => slot ⟨5, five_lt_middleRoundCount keccak⟩ = 1) ≤
      1 / (Fintype.card F128 : ℝ≥0∞) :=
  uniformProb_coord_eq_one _

end BinaryJoltQed.Piop.Keccak.Link
