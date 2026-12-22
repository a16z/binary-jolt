import BinaryJoltQed.Piop.Keccak.Proofs.Opening.Summands

/-!
# Completeness and soundness of the Keccak GKR tail

The tail turns the committed scalar and the last layer claim into boundary openings. An honest
prover makes it accept with true openings. A false last claim gives true openings with
probability at most `tailError`.

The committed scalar enters only when `1 < shape.segments`. Only then do the middle rounds run.
A false scalar then gives a true middle opening only through a sum-check collision, which the
middle rounds bound by `2 / |F|` each. With one segment the verifier uses zero and checks nothing
about the scalar.

The middle opening is an opening of the whole boundary table at a fresh slot point, segment zero
included. It authenticates the weighted sum over the segment starts after the first, because
only the committed scalar leaves out segment zero
(`crates/binary-jolt-verifier/src/stages/link/keccak.rs::Routing::finish`).

Both statements need a field of characteristic two, because each round recovers a coefficient
from the claim. They need `Params.WordTailDefined` only for more than one segment, because only
the middle opening divides by the factors $1 + \xi^{2^k}$. The input opening uses the fresh
slice point instead.

The round summands and their Boolean sums come from `Proofs/Opening/Summands.lean`. The
completeness and soundness of each phase come from `Proofs/Opening/QuadraticRounds.lean`. This
module puts the three phases and the boundary openings together.

## Main statements

* `middle_quad`: over the middle challenges, the middle summand is quadratic in each variable
  and sums to `middleValue`.
* `tail_complete`, `tail_sound`: the tail. Read `claims.BoundaryHolds start` as "every boundary
  opening the verifier outputs is true on the segment starts".
-/

namespace BinaryJoltQed.Piop.Keccak

open scoped ENNReal

variable {F : Type} [Field F] {shape : Shape}

/-- Value obtained by following one adaptive phase of the tail. -/
private def runPhase {n : ℕ} (p : Fin n → (Fin n → F) → Fin 2 → F)
    (v : F) (r : Fin n → F) : F :=
  foldRounds (fun k x => quadRound (p k (prefixOf r k.val)) (r k) x) v

/-- Transport the middle slot challenges when the middle check is present. -/
private def middleSlotPoint (h : 1 < shape.segments) (m : Fin shape.middleRoundCount → F) :
    Fin shape.slotLog → F :=
  fun i => m ⟨i.val, by simp [Shape.middleRoundCount, h]⟩

/-- A true middle opening authenticates the word in the terminal slot identity. -/
private def middleOK (params : Params F) (output : OutputClaim shape F)
    (head : HeadChallenges shape F) (start : States) (v : F) (p : TailProver shape F)
    (m : Fin shape.middleRoundCount → F) : Prop :=
  ∀ h : 1 < shape.segments,
    p.middleWord m ⟨0, by simp [Shape.middleCount, h]⟩ =
        middleTable params output start (middleSlotPoint h m) ∧
      runPhase p.middleRound v m = middleTarget params output head start (middleSlotPoint h m)

/-- The input check as a pair of identities, independent of the middle check. -/
private def inputOK (claim : Claim shape F) (start : States) (p : TailProver shape F)
    (m : Fin shape.middleRoundCount → F) (low : Fin 4 → F) (s : Fin shape.slotLog → F)
    (r : Fin 6 → F) : Prop :=
  muAt claim.mu low * slotSegment (segmentPoint claim.point) s 0 shape.segments *
      atSlices claim.weights (slotLane s) (p.slices m low s) =
    runPhase (p.slotRound m low) (runPhase (p.lowRound m) claim.value low) s ∧
  (∑ z : Fin 64, eqAt r z.val * p.slices m low s z) =
    ∑ z : Fin 64, eqAt r z.val *
      boundarySlice shape start (joinInstance low (packPoint claim.point)) s z

/-- A guarded verifier result satisfies its postcondition exactly when both checks hold. -/
private theorem guarded_result {A : Type} (P : Prop) [Decidable P] (v : A) (Q : A → Prop) :
    (∃ x, (if P then some v else none) = some x ∧ Q x) ↔ P ∧ Q v := by
  by_cases h : P <;> simp [h]

/-- Accepting the middle phase with a true opening is equivalent to the two middle identities. -/
private theorem middle_iff [DecidableEq F] (params : Params F)
    (htail : 1 < shape.segments → params.WordTailDefined) (output : OutputClaim shape F)
    (head : HeadChallenges shape F) (start : States) (v : F) (p : TailProver shape F)
    (m : Fin shape.middleRoundCount → F) (low : Fin 4 → F) (s : Fin shape.slotLog → F)
    (r : Fin 6 → F) :
    (∃ result, verifyMiddle params output head v (p.messages (m, low, s, r)) m = some result ∧
      ∀ opening ∈ result, opening.Holds (boundaryTable shape start)) ↔
      middleOK params output head start v p m := by
  by_cases h : 1 < shape.segments
  · simp only [verifyMiddle, dite_eq_left h, middleOK, forall_prop_of_true h,
      middleTarget, middleTable, slotWeight, runPhase]
    rw [guarded_result]
    simp only [TailProver.messages, Option.mem_def, Option.some.injEq, forall_eq',
      boundary_word params (htail h)]
    unfold middleSlotPoint
    constructor
    · rintro ⟨he, hw⟩
      exact ⟨hw, by rw [← hw, he]⟩
    · rintro ⟨hw, he⟩
      exact ⟨by rw [hw, he], hw⟩
  · simp [verifyMiddle, middleOK, h]

/-- Unpack the middle and input checks before analyzing the adaptive challenges. -/
private theorem tail_iff [DecidableEq F] (params : Params F)
    (htail : 1 < shape.segments → params.WordTailDefined) (output : OutputClaim shape F)
    (head : HeadChallenges shape F) (start : States) (v : F) (claim : Claim shape F)
    (p : TailProver shape F) (m : Fin shape.middleRoundCount → F) (low : Fin 4 → F)
    (s : Fin shape.slotLog → F) (r : Fin 6 → F) :
    (∃ claims, verifyTail params output head v claim (p.messages (m, low, s, r)) (m, low, s, r) =
      some claims ∧ claims.BoundaryHolds start) ↔
      middleOK params output head start v p m ∧ inputOK claim start p m low s r := by
  rw [← middle_iff params htail output head start v p m low s r]
  simp only [verifyTail]
  cases hv : verifyMiddle params output head v (p.messages (m, low, s, r)) m with
  | none => simp
  | some a =>
    simp only [Option.some.injEq, exists_eq_left', inputOK, runPhase]
    rw [guarded_result]
    simp only [TailProver.messages, Claims.BoundaryHolds, Opening.Holds, boundary_eval]
    exact and_left_comm

/-- Transporting a quadratic to an equal number of variables preserves its Boolean sum. -/
private theorem retag_quad {n k : ℕ} (h : n = k) {f : (Fin k → F) → F}
    (hq : TailQuadratic f) (v : F) (hs : (∑ i : Fin (2 ^ k), f (bitPoint F k i.val)) = v) :
    let g := fun r : Fin n → F => f (fun i => r ⟨i.val, by omega⟩)
    TailQuadratic g ∧ (∑ i : Fin (2 ^ n), g (bitPoint F n i.val)) = v := by
  subst n
  exact ⟨hq, hs⟩

/-- **The middle rounds, for more than one segment.** The middle summand has degree at
most two in each variable, and its Boolean sum is the middle value. The premise
`1 < shape.segments` makes the middle phase present. -/
theorem middle_quad (params : Params F) (output : OutputClaim shape F)
    (head : HeadChallenges shape F) (start : States) (h : 1 < shape.segments) :
    let g := fun m : Fin shape.middleRoundCount → F =>
      middleTarget params output head start (middleSlotPoint h m)
    TailQuadratic g ∧ (∑ i : Fin (2 ^ shape.middleRoundCount),
      g (bitPoint F shape.middleRoundCount i.val)) = middleValue params output start head := by
  apply retag_quad (show shape.middleRoundCount = shape.slotLog by simp [Shape.middleRoundCount, h])
    _ _ (middle_sum params output head start)
  exact (slotWeight_linear _ _ _ _ _).mul (slotEval_linear _ _)

/-- An honest prover makes the tail accept against every challenge with true boundary openings.
The last claim must hold on the segment starts. For more than one segment, the committed scalar
must equal `middleValue` and the word tail must be defined
(`crates/binary-jolt-keccak-gkr/src/backend.rs::ProvingClaim::prove_tail`). -/
theorem tail_complete [DecidableEq F] [CharP F 2] (params : Params F)
    {shape : Shape} (htail : 1 < shape.segments → params.WordTailDefined)
    (output : OutputClaim shape F)
    (head : HeadChallenges shape F) (committed : F) (claim : Claim shape F) (start : States)
    (hclaim : claim.Holds (levelStates shape start shape.depth))
    (hmiddle : 1 < shape.segments → committed = middleValue params output start head) :
    ∃ prover : TailProver shape F,
      ∀ challenges : TailChallenges shape F,
        ∃ claims, verifyTail params output head committed claim (prover.messages challenges)
            challenges = some claims ∧
          claims.BoundaryHolds start := by
  obtain ⟨pl, hl⟩ := (low_quad claim start).complete ((low_sum claim start).mp hclaim)
  choose ps hs using fun low =>
    (input_quad claim start low).complete (input_sum claim start low).symm
  have mid : ∃ pm : Fin shape.middleRoundCount → (Fin shape.middleRoundCount → F) → Fin 2 → F,
      ∀ m : Fin shape.middleRoundCount → F, ∀ h : 1 < shape.segments,
        runPhase pm committed m = middleTarget params output head start (middleSlotPoint h m) := by
    by_cases h : 1 < shape.segments
    · obtain ⟨hq, hv⟩ := middle_quad params output head start h
      obtain ⟨pm, hp⟩ := hq.complete ((hmiddle h).trans hv.symm)
      exact ⟨pm, fun m _ => hp m⟩
    · exact ⟨0, fun _ hh => (h hh).elim⟩
  obtain ⟨pm, hm⟩ := mid
  let p : TailProver shape F := {
    middleRound := pm
    middleWord := fun m _ => if h : 1 < shape.segments then
      middleTable params output start (middleSlotPoint h m) else 0
    lowRound := fun _ => pl
    slotRound := fun _ => ps
    slices := fun _ low => boundarySlice shape start (joinInstance low (packPoint claim.point)) }
  refine ⟨p, ?_⟩
  rintro ⟨m, low, s, r⟩
  rw [tail_iff params htail]
  refine ⟨fun h => ⟨by simp [p, h], hm m h⟩, ?_, rfl⟩
  change _ = runPhase (ps low) (runPhase pl claim.value low) s
  unfold runPhase
  rw [hl, hs, inputTarget_eq]

/-- Suppose the last claim fails on the segment starts, or there is more than one segment and the
committed scalar is not `middleValue`. Then against uniform challenges any adaptive prover gets
accepted true boundary openings with probability at most `tailError`. The word tail must be
defined for more than one segment
(`crates/binary-jolt-keccak-gkr/src/verify.rs::VerificationClaim::verify_tail_inner`). -/
theorem tail_sound [Fintype F] [DecidableEq F] [CharP F 2] (params : Params F)
    {shape : Shape} (htail : 1 < shape.segments → params.WordTailDefined)
    (output : OutputClaim shape F)
    (head : HeadChallenges shape F) (committed : F) (claim : Claim shape F) (start : States)
    (prover : TailProver shape F)
    (hfalse : ¬ claim.Holds (levelStates shape start shape.depth) ∨
      (1 < shape.segments ∧ committed ≠ middleValue params output start head)) :
    uniformProb (tailSpace shape)
        (fun challenges => ∃ claims,
          verifyTail params output head committed claim (prover.messages challenges)
              challenges = some claims ∧
            claims.BoundaryHolds start) ≤
      tailError F shape := by
  let q : ℝ≥0∞ := Fintype.card F
  have he : tailError F shape = ((2 * shape.middleRoundCount : ℕ) : ℝ≥0∞) / q +
      (((2 * 4 : ℕ) : ℝ≥0∞) / q + (((2 * shape.slotLog : ℕ) : ℝ≥0∞) / q + 6 / q)) := by
    unfold tailError
    rw [Nat.mul_add]
    simp only [Nat.cast_add, ENNReal.add_div, add_assoc, q, Nat.cast_ofNat]
  rw [he, tailSpace, ← Finset.univ_product_univ]
  rcases hfalse with hf | ⟨h, hf⟩
  · refine uniformProb_prod (fun _ => False) (by simp [uniformProb]) ?_
    intro m _
    rw [← Finset.univ_product_univ]
    have hl := (low_quad claim start).sound (mt (low_sum claim start).mpr hf) (prover.lowRound m)
    refine uniformProb_prod _ hl ?_
    intro low hlow
    rw [← Finset.univ_product_univ]
    have hs := (input_quad claim start low).sound
      (fun e => hlow (e.trans (input_sum claim start low))) (prover.slotRound m low)
    refine uniformProb_prod _ hs ?_
    intro s hslot
    let bits := boundarySlice shape start (joinInstance low (packPoint claim.point)) s
    by_cases hb : prover.slices m low s = bits
    · have bad (r : Fin 6 → F) : ¬ inputOK claim start prover m low s r := by
        intro hh
        apply hslot
        rw [inputTarget_eq]
        simpa only [hb, runPhase, bits] using hh.1.symm
      simp [uniformProb, tail_iff params htail, bad]
    · have hc := eqAt_collision (show 64 ≤ 2 ^ 6 by decide) _ _ hb
      refine (uniformProb_mono ?_).trans (by simpa using hc)
      intro r hw
      exact ((tail_iff params htail output head start committed claim prover m low s r).mp hw).2.2
  · obtain ⟨hq, hv⟩ := middle_quad params output head start h
    have hm := hq.sound (fun e => hf (e.trans hv)) prover.middleRound
    refine uniformProb_prod _ hm ?_
    intro m hbad
    have hnot : ¬ middleOK params output head start committed prover m :=
      fun hh => hbad (hh h).2
    simp [uniformProb, tail_iff params htail, hnot]

end BinaryJoltQed.Piop.Keccak
