import BinaryJoltQed.Piop.Stages.M.Outer.Handoff

/-!
# `spartan.outer` of RV64IM with its prologue inside one stage

This file holds an earlier description of `spartan.outer` on RV64IM, kept for the reserved RV64IM
chain, which still runs it. Here the stage `hostedOuterStage` runs the whole prologue inside it:
the draws of the sparse checks and of `γ` as `DrawStep`s in sequence (`prologueFrom`), each writing
its challenge into a slot of a vector of draws, then the draw of `τ`, then the hosted batch, with
the claims that no member reads passing beside the batch. The protocol's description of
`spartan.outer` is the three stages `Rv64imContext.sparsePrologue`, `Rv64imContext.auxDraw` and
`Rv64imContext.outerHostedStage` (`HostedRv64im.lean`); the last section of this file shows that
the two make the same draws, with the same claims and errors.

`DrawStep` (`Prologue.lean`) is one draw with its claims before and after it and the hosted group
that reads its challenge; `comparisonStep`, `decoderStep`, `signExtStep` and `auxStep`
(`Cert.lean`) are the draws, and `Rv64imContext.outerSteps` (`Blocks.lean`) lists them in Rust's
order (`crates/binary-jolt-verifier/src/bitz/sparse.rs:713-823`,
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:414-425`).

## Main definitions

* `PrologueState`, `prologueHolds`, `prologueStart`: the claims beside the draws, the claims after
  `k` steps, and the state before the first step.
* `claimsBesideDraw`, `setDraw`: the claims beside the draw of step `i`, and the state after
  it.
* `prologueFrom`: the last `m` steps in sequence; `prologueDrawError`: the error of step `i`.
* `prologueUnhosted`: the claims after the draws that no hosted member reads.
* `prologueGroup`, `hostedOuterBatch`: the steps' hosted groups, and the native batch extended
  by them.
* `vanishingResidualBeside`, `hostedBatchBesideUnhosted`: the claims carried through the
  prologue, and the hosted batch beside the claims that no member reads.
* `hostedOuterStage`, `hostedOuterOStage`: the stage with its prologue.
* `Rv64imContext.outerStage`: that stage on RV64IM, with the steps `outerSteps`.

## Main statements

* `prologueFrom_cert`, `prologueFrom_pre`, `prologueFrom_post`, `prologueFrom_errBound`: the
  steps in sequence are certified, with the sum of the steps' errors.
* `hostedOuterStage_cert`, `hostedOuterStage_pre`, `hostedOuterStage_post`,
  `hostedOuterStage_errBound`: the stage is certified; its claims and its error.
* `Rv64imContext.outerStage_cert`, `Rv64imContext.outerStage_decoder_cert`: on RV64IM it is
  certified, and the claims before its decoder draws hold on a true front output.
* `Rv64imContext.outerSteps_agree`: its steps are the draws of the sparse prologue, then `γ`.
* `Rv64imContext.outerStage_pre_iff`, `Rv64imContext.outerSteps_loss_sum`: its input claims and
  prologue error are those of `sparsePrologue` and `auxDraw`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive OracleComp
open BinaryJoltQed.Protocol
open BinaryJoltQed.Piop.Integer
open BinaryJoltQed.Piop.Integer.Records (Block)
open BinaryJoltQed.Verifier (Admitted)
open BinaryJoltQed.Verifier.Transcript (F128)
open scoped ENNReal

/-! ## The prologue as one stage -/

section Prologue

variable {O : OracleBundle} {X : Type} {n : ℕ} (steps : Fin n → DrawStep O X)
  (Rest : X → O.Data → Prop)

/-- **The claims of the prologue beside its draws**: the claims `x`, and the challenge of each
step in its slot. -/
abbrev PrologueState : Type :=
  X × ((i : Fin n) → (steps i).Challenge)

/-- **The state before the first draw**: the claims `x` and every slot at its initial value. -/
def prologueStart (x : X) : PrologueState steps :=
  (x, fun i => (steps i).initial)

/-- **The claims after `k` steps**: the claim after the draw of each step before `k` at the
challenge in its slot, the claim before the draw of each later step, and `Rest`. -/
def prologueHolds (k : ℕ) (s : PrologueState steps) (d : O.Data) : Prop :=
  (∀ i : Fin n, i.val < k → (steps i).After s.1 (s.2 i) d) ∧
    (∀ i : Fin n, k ≤ i.val → (steps i).Before s.1 d) ∧ Rest s.1 d

/-- **The claims after the prologue that no hosted member reads**: the unhosted part of each
step's claim after its draw, at the challenge in its slot, and `Rest`. After the batch of
`spartan.outer` these are the only claims of the prologue still to be discharged; the hosted
groups reduce the rest to their output claims. -/
def prologueUnhosted (s : PrologueState steps) (d : O.Data) : Prop :=
  (∀ i : Fin n, (steps i).Unhosted s.1 (s.2 i) d) ∧ Rest s.1 d

/-- **The claims after every draw are the hosted groups' input claims beside the kept claims.**
The claims after `n` steps hold exactly when every step's group has true input claims at its
challenge and `prologueUnhosted` holds. -/
theorem prologueHolds_iff_unhosted (s : PrologueState steps) (d : O.Data) :
    prologueHolds steps Rest n s d ↔
      (∀ i, (steps i).group.Pre (s.1, s.2 i) d) ∧ prologueUnhosted steps Rest s d := by
  refine ⟨fun ⟨a, _, r⟩ => ⟨fun i => ((steps i).after_iff _ _ d |>.mp (a i i.isLt)).1,
    fun i => ((steps i).after_iff _ _ d |>.mp (a i i.isLt)).2, r⟩, fun ⟨g, u, r⟩ =>
    ⟨fun i _ => ((steps i).after_iff _ _ d).mpr ⟨g i, u i⟩,
      fun i h => absurd i.isLt (Nat.not_lt.mpr h), r⟩⟩

/-- **The claims beside the draw of step `i`**: those of `prologueHolds i` other than the claim
before step `i`. -/
def claimsBesideDraw (i : Fin n) (s : PrologueState steps) (d : O.Data) : Prop :=
  (∀ j : Fin n, j.val < i.val → (steps j).After s.1 (s.2 j) d) ∧
    (∀ j : Fin n, i.val < j.val → (steps j).Before s.1 d) ∧ Rest s.1 d

/-- The state after step `i`: its challenge written into its slot. -/
def setDraw (i : Fin n) (y : WithValue (PrologueState steps) (steps i).Challenge) :
    PrologueState steps :=
  (y.claims.1, Function.update y.claims.2 i y.value)

/-- **The last `m` steps in sequence**, steps `n − m` to `n − 1`; with no step the stage passes
the claims on. -/
def prologueFrom : (m : ℕ) → m ≤ n → Stage O (PrologueState steps) (PrologueState steps)
  | 0, _ => passStage (prologueHolds steps Rest n)
  | m + 1, h =>
    ((steps ⟨n - (m + 1), by omega⟩).stage Prod.fst
      (claimsBesideDraw steps Rest ⟨n - (m + 1), by omega⟩)).seq
      (prologueFrom m (Nat.le_of_succ_le h)) (setDraw steps ⟨n - (m + 1), by omega⟩)

/-- **The claims before step `i`** are the claim before its draw beside the claims that the
draw carries (`claimsBesideDraw`). -/
theorem prologueHolds_iff (i : Fin n) (s : PrologueState steps) (d : O.Data) :
    prologueHolds steps Rest i.val s d ↔
      (steps i).Before s.1 d ∧ claimsBesideDraw steps Rest i s d := by
  refine ⟨fun ⟨a, b, r⟩ => ⟨b i le_rfl, a, fun j hj => b j hj.le, r⟩,
    fun ⟨bi, a, b, r⟩ => ⟨a, fun j hj => ?_, r⟩⟩
  rcases hj.lt_or_eq with hj | hj
  · exact b j hj
  · exact (Fin.ext hj : i = j) ▸ bi

/-- **The claims after step `i`**, once its challenge is in its slot, are the claim after its
draw at that challenge beside the claims that the draw carried. -/
theorem prologueHolds_write (i : Fin n) (y : WithValue (PrologueState steps) (steps i).Challenge)
    (d : O.Data) :
    prologueHolds steps Rest (i.val + 1) (setDraw steps i y) d ↔
      (steps i).After y.claims.1 y.value d ∧ claimsBesideDraw steps Rest i y.claims d := by
  have other (j : Fin n) (hj : j ≠ i) : (setDraw steps i y).2 j = y.claims.2 j :=
    Function.update_of_ne hj _ _
  have same : (setDraw steps i y).2 i = y.value := Function.update_self _ _ _
  refine ⟨fun ⟨a, b, r⟩ => ⟨same ▸ a i (Nat.lt_succ_self _), fun j hj => ?_,
    fun j hj => b j hj, r⟩,
    fun ⟨ai, a, b, r⟩ => ⟨fun j hj => ?_, fun j hj => b j hj, r⟩⟩
  · have := a j (by omega)
    rwa [other j (Fin.ne_of_lt hj)] at this
  · rcases Nat.lt_succ_iff_lt_or_eq.mp hj with hj | hj
    · rw [other j (Fin.ne_of_lt hj)]
      exact a j hj
    · obtain rfl : j = i := Fin.ext hj
      rw [same]
      exact ai

/-- **The input claims of the last `m` steps** are the claims after the first `n − m` steps. -/
theorem prologueFrom_pre : ∀ (m : ℕ) (h : m ≤ n) s d,
    (prologueFrom steps Rest m h).Pre s d ↔ prologueHolds steps Rest (n - m) s d
  | 0, _, _, _ => Iff.rfl
  | m + 1, _, s, d => ((steps _).pre _ _ s d).trans
    (prologueHolds_iff steps Rest ⟨n - (m + 1), by omega⟩ s d).symm

/-- **The output claims of the last `m` steps** are the claims after all `n` steps. -/
theorem prologueFrom_post : ∀ (m : ℕ) (h : m ≤ n) s d,
    (prologueFrom steps Rest m h).Post s d ↔ prologueHolds steps Rest n s d
  | 0, _, _, _ => Iff.rfl
  | m + 1, h, s, d => prologueFrom_post m (Nat.le_of_succ_le h) s d

/-- **The steps in sequence are certified.** Each step is certified, and the claims after step
`i`, its claim at the challenge beside its carried claims, are the claims after `i + 1` steps
once the challenge is in its slot. -/
theorem prologueFrom_cert : ∀ (m : ℕ) (h : m ≤ n), (prologueFrom steps Rest m h).Cert
  | 0, _ => passStage_cert _
  | m + 1, h => by
    refine Stage.Cert.seq ((steps _).cert _ _) (prologueFrom_cert m (Nat.le_of_succ_le h))
      fun y d => ?_
    rw [(steps _).post, prologueFrom_pre]
    have e : n - m = (n - (m + 1)) + 1 := by omega
    rw [e]
    exact (prologueHolds_write steps Rest ⟨n - (m + 1), by omega⟩ y d).symm

/-- The error of step `i`, `0` past the last step. -/
def prologueDrawError (i : ℕ) : ℝ≥0∞ :=
  if h : i < n then (steps ⟨i, h⟩).loss else 0

/-- **The error of the last `m` steps** is the sum of their errors. -/
theorem prologueFrom_errBound_Ico : ∀ (m : ℕ) (h : m ≤ n),
    (prologueFrom steps Rest m h).errBound = ∑ i ∈ Finset.Ico (n - m) n, prologueDrawError steps i
  | 0, _ => by rw [Nat.sub_zero, Finset.Ico_self, Finset.sum_empty]; rfl
  | m + 1, h => by
    have lt : n - (m + 1) < n := by omega
    change ((steps ⟨n - (m + 1), lt⟩).stage _ _).errBound +
      (prologueFrom steps Rest m (Nat.le_of_succ_le h)).errBound = _
    rw [(steps _).errBound, prologueFrom_errBound_Ico m, Finset.sum_eq_sum_Ico_succ_bot lt,
      prologueDrawError, dite_eq_left lt, show n - (m + 1) + 1 = n - m by omega]

/-- **The error of the prologue is the sum of the steps' errors.** -/
theorem prologueFrom_errBound :
    (prologueFrom steps Rest n le_rfl).errBound = ∑ i, (steps i).loss := by
  rw [prologueFrom_errBound_Ico, Nat.sub_self, ← Finset.range_eq_Ico,
    ← Fin.sum_univ_eq_sum_range]
  exact Finset.sum_congr rfl fun i _ => dite_eq_left i.isLt

/-- **The claims before the first step**: every step's claim before its draw, and `Rest`. -/
theorem prologueHolds_start (x : X) (d : O.Data) :
    prologueHolds steps Rest 0 (prologueStart steps x) d ↔
      (∀ i, (steps i).Before x d) ∧ Rest x d :=
  ⟨fun ⟨_, b, r⟩ => ⟨fun i => b i (Nat.zero_le _), r⟩,
    fun ⟨b, r⟩ => ⟨fun _ h => absurd h (Nat.not_lt_zero _), fun i _ => b i, r⟩⟩

end Prologue

/-! ## The hosted groups of the steps -/

section Group

variable {O : OracleBundle} {X : Type} {n : ℕ} (steps : Fin n → DrawStep O X)

/-- **The hosted groups of the prologue's steps**, joined, each reading the claims and its own
challenge, and passing the prologue's claims and draws to the output. -/
def prologueGroup : HostedGroup O (PrologueState steps)
    (PrologueState steps × JoinOut n fun i => (steps i).Out) :=
  (HostedGroup.join n fun i => (steps i).group.comap fun s => (s.1, s.2 i)).keepInput

/-- **The hosted groups of the prologue satisfy the member facts and defer nothing**: each step's
group does, read at its own challenge, and a join of such groups does. -/
theorem prologueGroup_memberFacts :
    (prologueGroup steps).MemberFacts ∧ (prologueGroup steps).deferred = none :=
  let h := HostedGroup.join_memberFacts n
    (fun i => (steps i).group.comap fun s : PrologueState steps => (s.1, s.2 i))
    (fun i => (steps i).facts.comap _) fun i => (steps i).undeferred
  ⟨h.1.keepInput, h.2⟩

/-- **The input claims of the joined groups**: those of every step's group at its challenge. -/
theorem prologueGroup_pre_iff (s : PrologueState steps) (d : O.Data) :
    (prologueGroup steps).Pre s d ↔ ∀ i, (steps i).group.Pre (s.1, s.2 i) d :=
  HostedGroup.join_pre n _ s d

/-- **The input claims of the joined groups** hold once every step's claim after its draw does. -/
theorem prologueGroup_pre {s : PrologueState steps} {d : O.Data}
    (h : ∀ i, (steps i).After s.1 (s.2 i) d) : (prologueGroup steps).Pre s d :=
  (HostedGroup.join_pre n _ s d).mpr fun i => (steps i).group_pre _ _ _ (h i)

/-- **The output claims of the joined groups**: those of every step's group. -/
theorem prologueGroup_post (y : PrologueState steps × JoinOut n fun i => (steps i).Out)
    (d : O.Data) :
    (prologueGroup steps).Post y d ↔ ∀ i, (steps i).group.Post (y.2.get i) d :=
  HostedGroup.join_post n _ y.2 d

variable {In₀ Out₀ : Type} (base : Batch O In₀ Out₀)

/-- **The hosted batch of `spartan.outer`**: the native batch `base` extended by the joined
groups of the prologue's steps. Its members are the native members, then the hosted members in
the steps' order; it has `max n₀ n_h` rounds, with the native block at the tail
(`crates/binary-jolt-verifier/src/verifier/outer.rs:222-241` for the order of the hosted
members, `crates/binary-jolt-verifier/src/stages/engine.rs:598-628` for the placement). -/
def hostedOuterBatch : Batch O (In₀ × PrologueState steps)
    (Out₀ × (PrologueState steps × JoinOut n fun i => (steps i).Out)) :=
  hostExtend base (prologueGroup steps)

/-- **The hosted batch satisfies its member facts** when the native batch does. -/
theorem hostedOuterBatch_memberFacts (hB : base.MemberFacts) :
    (hostedOuterBatch steps base).MemberFacts :=
  hostExtend_memberFacts hB (prologueGroup_memberFacts steps).1
    (.inr (prologueGroup_memberFacts steps).2)

/-- **The rounds of the hosted batch**: the larger of the native rounds and the joined groups'. -/
theorem hostedOuterBatch_rounds :
    (hostedOuterBatch steps base).rounds = max base.rounds (prologueGroup steps).rounds :=
  rfl

/-- **The native offset**: variable `k` of a native member is bound in round `N − n₀ + c`, where
`c` is its round in the native batch, `n₀` the native rounds and `N` the hosted batch's
(`crates/binary-jolt-verifier/src/stages/hosted.rs::HostSchedule::native_offset`, lines
160-163). -/
theorem hostedOuterBatch_coords_native (m : base.Member) (k : Fin (base.window m).len) :
    (((hostedOuterBatch steps base).window (.inl m)).coords k).val =
      (hostedOuterBatch steps base).rounds - base.rounds + ((base.window m).coords k).val :=
  hostExtend_coords_inl base (prologueGroup steps) m k

end Group

/-! ## The stage with its prologue -/

section Stage

variable {O : OracleBundle} {X : Type}
variable {admitted : Admitted} (bitsOf : O.Data → BitTable admitted)
  (rows : Tables.PublicRows admitted.logKRam admitted.logKBytecode) (route : Tables.RouteTensor)

variable {n : ℕ} (steps : Fin n → DrawStep O X) (Rest : X → O.Data → Prop)

/-- The carried claims of the prologue: the lane residual vanishes, beside `Rest`. -/
def vanishingResidualBeside (x : X) (d : O.Data) : Prop :=
  OuterResidualVanishes (bitsOf d) rows route ∧ Rest x d

/-- **The hosted batch beside the prologue's unhosted claims**: the batch reads the claims after
the comparison, decoder and auxiliary draws as its hosted members' input claims and reduces them to
their output claims; it passes the prologue's state to its output, so the claims that no member
reads (`prologueUnhosted`: the zero claims of the sign extensions and `Rest`) pass beside it. Rust
hosts one member per comparison and decoder block, whose input claims are `0` and the combined
decoder claim (`crates/binary-jolt-verifier/src/bitz/sparse.rs:761-801`, read by
`SparseHost::input` at lines 553-555), then the auxiliary member
(`crates/binary-jolt-verifier/src/verifier/outer.rs:222-241`); the sign-extension claims have no
member and are registered as native endpoints
(`crates/binary-jolt-verifier/src/bitz/sparse.rs:804-814` and 839-841). -/
def hostedBatchBesideUnhosted :
    Stage O (WithValue SpartanOuterInput (Fin (6 + admitted.logT) → F128) × PrologueState steps)
      (SpartanOuterOutput admitted × (PrologueState steps × JoinOut n fun i => (steps i).Out)) :=
  (hostedOuterBatch steps (outerBatch admitted bitsOf rows route)).stage.besideKept Prod.snd
    (fun y => y.2.1) (prologueUnhosted steps Rest)

/-- **The hosted `spartan.outer` of RV64IM.** It reduces the vanishing of the lane residual, and
the sparse and auxiliary claims of the integer front, to claims at one batch point.

1. *The prologue* (`prologueFrom`): the verifier draws, block by block in opcode order, the
   comparison challenges `τ, ξ, α, β`, the decoder coefficients `c_Q, c_G` and the sign-extension
   challenges `τ, ξ`, then the auxiliary coefficients `γ`. The prover sends nothing here except
   the grinding nonce, which the stage does not model
   (`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:397-420`).
2. *The draw of `τ ∈ F^{6+t}`* (`outerTauStage`): the verifier draws `τ` and checks nothing.
3. *The batch* (`hostedBatchBesideUnhosted`): the verifier draws one coefficient `β_m` per member.
   The members are the native claim `∑_{i,j} eq(τ, (i, j)) (A B′ + C″)[i, j] = 0` and the hosted
   members (the comparison and decoder members of the blocks, then the auxiliary member). The prover
   sends the round polynomials of the batched Sum-check, then at the batch point `(ρ₁, r₁)` the
   native values `az, bz, cz` of `A, B′, C″` and the members' endpoint values. The verifier checks
   every round sum and the terminal check.

*Claims.* The input is the claims `x` with every slot at its initial value (`prologueStart`); the
input claim is every step's claim before its draw, the vanishing of the lane residual and `Rest`
(`hostedOuterStage_pre`). The output is the native claims `(ρ₁, r₁, az, bz, cz)`, the prologue's
claims and draws, and the output claims of every hosted group: the sparse endpoint values at their
members' points and the auxiliary partials at the auxiliary member's point
(`hostedOuterStage_post`). The claims of the prologue that no member reads (`prologueUnhosted`: the
zero claims of the sign extensions and `Rest`) pass beside the batch. The native member reads the
lane witness that `route` routes from the bit table and the public rows `rows`.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:396-465` -/
def hostedOuterStage :
    Stage O (PrologueState steps)
      (SpartanOuterOutput admitted × (PrologueState steps × JoinOut n fun i => (steps i).Out)) :=
  (prologueFrom steps (vanishingResidualBeside bitsOf rows route Rest) n le_rfl).seq
    ((outerTauStage bitsOf rows route (prologueHolds steps Rest n)).seq
      (hostedBatchBesideUnhosted bitsOf rows route steps Rest)
      fun y => (⟨⟨⟩, y.value⟩, y.claims)) id

/-- The claims after the prologue with `vanishingResidualBeside` are the vanishing residual beside
the claims after the prologue with `Rest`. -/
theorem prologueHolds_vanishingResidualBeside (s : PrologueState steps) (d : O.Data) :
    prologueHolds steps (vanishingResidualBeside bitsOf rows route Rest) n s d ↔
      OuterResidualVanishes (bitsOf d) rows route ∧ prologueHolds steps Rest n s d :=
  ⟨fun ⟨a, b, v, r⟩ => ⟨v, a, b, r⟩, fun ⟨v, a, b, r⟩ => ⟨a, b, v, r⟩⟩

/-- **The hosted `spartan.outer` is certified.** The prologue is certified step by step, the draw of
`τ` from the vanishing residual it carries, and the hosted batch from its member facts. At the seam
the claims after the draws are exactly the hosted groups' input claims beside the unhosted claims
(`prologueHolds_iff_unhosted`): the batch reduces the former and passes the latter beside it. -/
theorem hostedOuterStage_cert : (hostedOuterStage bitsOf rows route steps Rest).Cert := by
  refine (prologueFrom_cert steps _ n le_rfl).seq
    ((outerTauStage_cert bitsOf rows route _).seq
      (((hostedOuterBatch steps _).stage_cert (hostedOuterBatch_memberFacts steps _
        (outerBatch_memberFacts admitted bitsOf rows route))).besideKept
          (Batch.stage_keeps _ fun _ _ _ _ _ => rfl) _) fun y d => ?_) fun s d => ?_
  · refine ⟨fun ⟨claim, hold⟩ => ?_, fun ⟨⟨claim, group⟩, kept⟩ => ⟨claim, ?_⟩⟩
    · obtain ⟨group, kept⟩ := (prologueHolds_iff_unhosted steps Rest y.claims d).mp hold
      exact ⟨⟨claim, (prologueGroup_pre_iff steps y.claims d).mpr group⟩, kept⟩
    · exact (prologueHolds_iff_unhosted steps Rest y.claims d).mpr
        ⟨(prologueGroup_pre_iff steps y.claims d).mp group, kept⟩
  · exact (prologueFrom_post steps _ n le_rfl s d).trans
      (prologueHolds_vanishingResidualBeside bitsOf rows route steps Rest s d)

/-- **The input claims of the hosted `spartan.outer`** at the start of the prologue: every step's
claim before its draw (the comparisons pass, the decoder pieces and the auxiliary claims are
true, the destination words are sign-extended), the lane residual vanishes, and `Rest`. -/
theorem hostedOuterStage_pre (x : X) (d : O.Data) :
    (hostedOuterStage bitsOf rows route steps Rest).Pre (prologueStart steps x) d ↔
      (∀ i, (steps i).Before x d) ∧ OuterResidualVanishes (bitsOf d) rows route ∧ Rest x d := by
  refine (prologueFrom_pre steps _ n le_rfl _ d).trans ?_
  rw [Nat.sub_self]
  exact prologueHolds_start steps _ x d

/-- **The output claims of the hosted `spartan.outer`**: the native values are `A`, `B′`, `C″` at
`(ρ₁, r₁)`; the output claims of every step's group hold (the sparse endpoint values and the
auxiliary partials are the honest ones at their points); the unhosted claim of every step holds at
its challenge, which is the zero claim of each sign extension and nothing for the other steps; and
`Rest`. The comparison, decoder and auxiliary claims are not output claims: the hosted groups
reduce them to their endpoint claims. -/
theorem hostedOuterStage_post
    (y : SpartanOuterOutput admitted × (PrologueState steps × JoinOut n fun i => (steps i).Out))
    (d : O.Data) :
    (hostedOuterStage bitsOf rows route steps Rest).Post y d ↔
      (y.1.values = outerTrueValues (bitsOf d) y.1.ρ₁ y.1.r₁ rows route ∧
        ∀ i, (steps i).group.Post (y.2.2.get i) d) ∧ prologueUnhosted steps Rest y.2.1 d :=
  and_congr (and_congr Iff.rfl (prologueGroup_post steps y.2 d)) Iff.rfl

/-- **The error of the hosted `spartan.outer`**: the sum of the prologue's errors, `(6 + t) / |F|`
at `τ`, and the hosted batch's `(1 + ∑_j deg_j) / |F|` over its `N = max (6 + t) n_h` rounds,
where `deg_j` is the larger of the native degree `3` on the last `6 + t` rounds (`1` before) and
the hosted groups' padded degrees.

Rust draws the sparse prologue and the auxiliary coefficients as one phase, under one grinding
check priced by the largest loss of the phase: `max(1, m + 7, m + 6)` over the blocks
(`crates/binary-jolt-verifier/src/bitz/sparse.rs:391-423`). Here each draw is its own stage and
the bound charges every draw: `∑ (m + 7) / |F|` over the comparisons, `1 / |F|` per decoder,
`∑ (m + 6) / |F|` over the sign extensions and `1 / |F|` for `γ` with two levels or more. This sum
is at least Rust's largest loss and at most the number of draws times it, so the Lean bound is
looser than Rust's accounting by at most that factor; the grinding bits that Rust adds are not
modelled. -/
theorem hostedOuterStage_errBound : (hostedOuterStage bitsOf rows route steps Rest).errBound =
    ∑ i, (steps i).loss + (((6 + admitted.logT : ℕ) : ℝ≥0∞) / Fintype.card F128 +
      (1 + ∑ j : Fin (max (6 + admitted.logT) (prologueGroup steps).rounds),
        ((max (paddedDegree _ (outerBatch admitted bitsOf rows route).degree j)
          (paddedDegree _ (prologueGroup steps).degree j) : ℕ) : ℝ≥0∞)) /
        Fintype.card F128) := by
  change (prologueFrom steps _ n le_rfl).errBound +
    (_ + (hostedOuterBatch steps (outerBatch admitted bitsOf rows route)).errBound) = _
  rw [prologueFrom_errBound, hostedOuterBatch, hostExtend_errBound]
  rfl

/-- **The hosted `spartan.outer` as an oracle stage**: it commits nothing, so its output oracles
are its input oracles, whatever they are; on RV64IM they are the trace beside the auxiliary
payload. -/
abbrev hostedOuterOStage :
    OStage O O (PrologueState steps)
      (SpartanOuterOutput admitted × (PrologueState steps × JoinOut n fun i => (steps i).Out)) :=
  OStage.ofStage (hostedOuterStage bitsOf rows route steps Rest)

/-- **The hosted `spartan.outer` as an oracle stage is certified.** -/
theorem hostedOuterOStage_cert : (hostedOuterOStage bitsOf rows route steps Rest).Cert :=
  (hostedOuterStage_cert bitsOf rows route steps Rest).toOStage

end Stage

/-! ## On RV64IM, and the agreement with the three stages -/

/-- **Every step's claim before its draw** is the claim of each step of the list. -/
theorem sparseBefore_iff {O : OracleBundle} {X : Type} :
    ∀ (steps : List (SparseDraw O X)) (x : X) (d : O.Data),
      SparseBefore steps x d ↔ ∀ t ∈ steps, t.Before x d
  | [], _, _ => ⟨fun _ _ h => (List.not_mem_nil h).elim, fun _ => trivial⟩
  | _ :: ts, x, d => (and_congr Iff.rfl (sparseBefore_iff ts x d)).trans
    (List.forall_mem_cons (p := fun t : SparseDraw O X => t.Before x d)).symm

namespace Rv64imContext

variable (ctx : Rv64imContext) (inputOf : Block → ctx.front.Split → DecoderInput)

/-- What a step of the prologue says to the rest of the protocol: its claim before the draw, its
error and the type of its hosted group's output claims. -/
abbrev DrawProfile : Type 1 :=
  (ctx.FrontOutput → ctx.front.extended.Data → Prop) × ℝ≥0∞ × Type

/-- **The steps of one block are its sparse draws**, read through their claims before the draws,
errors and output types. -/
theorem blockSteps_agree (block : Block) :
    (ctx.blockSteps inputOf block).map (fun s => ((s.Before, s.loss, s.Out) : ctx.DrawProfile)) =
      (ctx.blockSparseDraws inputOf block).map
        (fun t => ((t.Before, t.loss, t.Out) : ctx.DrawProfile)) := by
  unfold blockSteps blockSparseDraws blockDecoderSteps blockDecoderDraws
  simp only [List.map_append]
  congr 1
  · congr 1
    · split <;> rfl
    · split <;> rfl
  · split <;> rfl

/-- **The old steps of the prologue are the sparse draws, then `γ`**, read through their claims
before the draws, errors and output types. -/
theorem outerSteps_agree :
    (ctx.outerSteps inputOf).map (fun s => ((s.Before, s.loss, s.Out) : ctx.DrawProfile)) =
      (ctx.sparseSteps inputOf).map (fun t => ((t.Before, t.loss, t.Out) : ctx.DrawProfile)) ++
        [((fun x d => AuxClaimsHold ctx.front.levels (ctx.frontAuxClaims x) d.2,
          if ctx.front.levels.nonterminalCount = 0 then 0 else (Fintype.card F128 : ℝ≥0∞)⁻¹,
          AuxOpeningClaim ctx.front.levels) : ctx.DrawProfile)] := by
  simp only [outerSteps, sparseSteps, List.map_append, List.map_flatMap, blockSteps_agree]
  rfl

/-- **The old steps' claims before their draws** are those of the sparse draws and the auxiliary
claims. -/
theorem outerSteps_before_iff (x : ctx.FrontOutput) (d : ctx.front.extended.Data) :
    (∀ s ∈ ctx.outerSteps inputOf, s.Before x d) ↔
      SparseBefore (ctx.sparseSteps inputOf) x d ∧
        AuxClaimsHold ctx.front.levels (ctx.frontAuxClaims x) d.2 := by
  have h := congrArg (List.map fun f : ctx.DrawProfile => f.1 x d) (ctx.outerSteps_agree inputOf)
  simp only [List.map_map, List.map_append, List.map_cons, List.map_nil, Function.comp_def] at h
  have lhs : (∀ s ∈ ctx.outerSteps inputOf, s.Before x d) ↔
      ∀ p ∈ (ctx.outerSteps inputOf).map fun s => s.Before x d, p :=
    (List.forall_mem_map (P := id)).symm
  rw [sparseBefore_iff, lhs, h]
  simp only [List.forall_mem_append, List.forall_mem_map, List.forall_mem_singleton]

variable {admitted : Admitted} (bitsOf : ctx.front.extended.Data → BitTable admitted)
  (bytecode : Memory.Bytecode.NativeConfiguration admitted) (routes : Protocol.Routes.Context)
  (Rest : ctx.FrontOutput → ctx.front.extended.Data → Prop)

/-- **The hosted `spartan.outer` of RV64IM** on the data after the front, with the steps of
`outerSteps`. Its lane witness is routed from the bit table and the configured public rows
`bytecode.pub` by the RV64IM lane route tensor at the layout context `routes`
(`rv64imRouteTensors`), as Rust routes it for the RV64IM configuration
(`crates/binary-jolt-verifier/src/preprocessing.rs::route_tensors`, lines 371-378). -/
abbrev outerStage :=
  hostedOuterStage bitsOf bytecode.pub (rv64imRouteTensors routes) (ctx.outerSteps inputOf).get
    Rest

/-- **The hosted `spartan.outer` of RV64IM is certified**, from the claims before the prologue's
draws and the vanishing lane residual to the native output claims at `(ρ₁, r₁)`, the endpoint
claims of the hosted groups and the zero claims of the sign extensions, with the carried claims
`Rest` on both sides (`hostedOuterStage_cert`). -/
theorem outerStage_cert : (ctx.outerStage inputOf bitsOf bytecode routes Rest).Cert :=
  hostedOuterStage_cert bitsOf _ _ _ Rest

/-- **The hosted `spartan.outer` of RV64IM at the decoder pieces read from the split** is
certified, and on every true front output the claim before each of its decoder draws holds: the
draws of the class blocks that `outerSteps` visits read pieces that hold on the blocks' records.
`crates/binary-jolt-verifier/src/bitz/sparse.rs:737-815` (the decoder draws at 771-803) -/
theorem outerStage_decoder_cert :
    (ctx.outerStage ctx.decoderInput bitsOf bytecode routes Rest).Cert ∧
    ∀ y ∈ ctx.front.outputLanguage, ∀ block ∈ ctx.front.plan.layout.classBlocks,
      ∀ s ∈ ctx.blockDecoderSteps ctx.decoderInput block, s.Before y.1 y.2 :=
  ⟨ctx.outerStage_cert _ bitsOf bytecode routes Rest,
    fun _ hy _ hb _ hs => ctx.decoderStep_before hy hb hs⟩

/-- **The input claims of the old composite are those of the new script**: at the start of its
prologue, `outerStage` asks for the claims before the sparse prologue, the front's auxiliary
claims (before `γ`), the vanishing lane residual (before `τ`) and the carried claims `Rest`. -/
theorem outerStage_pre_iff (x : ctx.FrontOutput) (d : ctx.front.extended.Data) :
    (ctx.outerStage inputOf bitsOf bytecode routes Rest).Pre (prologueStart _ x) d ↔
      ((ctx.sparsePrologue inputOf).Pre x d ∧
        AuxClaimsHold ctx.front.levels (ctx.frontAuxClaims x) d.2) ∧
        OuterResidualVanishes (bitsOf d) bytecode.pub (rv64imRouteTensors routes) ∧ Rest x d := by
  refine (hostedOuterStage_pre _ _ _ _ Rest x d).trans (and_congr ?_ Iff.rfl)
  refine ⟨fun h => (ctx.outerSteps_before_iff inputOf x d).mp fun s hs => ?_,
    fun h i => (ctx.outerSteps_before_iff inputOf x d).mpr h _ (List.get_mem _ i)⟩
  obtain ⟨i, rfl⟩ := List.mem_iff_get.mp hs
  exact h i

/-- **The prologue error of the old composite is the error of the sparse prologue plus that of
`γ`**: the sum of the steps' errors in `hostedOuterStage_errBound` is the sum over `sparseSteps` and
the error of the draw of `γ`, `1 / |F|` with two levels or more. -/
theorem outerSteps_loss_sum
    (Carry : WithValue ctx.FrontOutput (SparseDraws (ctx.sparseSteps inputOf)) →
      ctx.front.extended.Data → Prop) :
    ∑ i, ((ctx.outerSteps inputOf).get i).loss =
      (ctx.sparsePrologue inputOf).errBound + (ctx.auxDraw inputOf Carry).errBound := by
  have h := congrArg (List.map fun f : ctx.DrawProfile => f.2.1) (ctx.outerSteps_agree inputOf)
  simp only [List.map_map, List.map_append, List.map_cons, List.map_nil, Function.comp_def] at h
  refine (Fin.sum_univ_fun_getElem (ctx.outerSteps inputOf) fun s => s.loss).trans ?_
  rw [h, List.sum_append, List.sum_singleton, sparsePrologueStage_errBound, auxDrawStage_errBound]

end Rv64imContext

end BinaryJoltQed.Piop.Stages
