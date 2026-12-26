import BinaryJoltQed.Piop.Stages.HostedBatch

/-!
# A batch extended by hosted members is certified

This file proves that a native batch extended by a hosted group (`hostExtend`) is a certified
stage when the native members and the group's members satisfy their member facts and at most one
of the two blocks defers a member. Its error is the error of a batch over the merged schedule,
`(1 + ∑_j deg_j) / |F|`, where `deg_j` is the larger of the two blocks' degrees in round `j` and
`1` where a block is idle.

The member facts carry over block by block. A member's polynomial, window and point in the
extended batch are those of its block, moved to the tail, and its idle factor over all `N` rounds
is the block's idle factor times its own (`MemberWindow.idleScale_comp`). The extended batch hands
each block its coefficients times the block's idle factor, so the residual of a deferred member,
which the extended batch's verifier computes with the member's weight over all rounds, is the
residual the block's own facts describe.

## Main statements

* `hostExtend_memberFacts`: the member facts of the extended batch, from those of the native batch
  and of the group, when at most one of them defers a member.
* `hostExtend_errBound`: the error of the extended batch in closed form.
* `hostExtend_stage_cert`, `hostExtend_stageWithSide_cert`: the extended batch is certified, also
  with a side family of the native batch.

## References

* `crates/binary-jolt-verifier/src/stages/engine.rs::verify` (lines 684-810): the run of the merged
  batch; the rejection of a second deferral (lines 766-778).
* `crates/binary-jolt-verifier/src/stages/hosted.rs::HostSchedule::merge_widths` (lines 95-119):
  the merged degrees.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive
open Verifier.Transcript (F128)
open scoped ENNReal NNReal

variable {O : OracleBundle} {In₀ Out₀ In₁ Out₁ : Type} {base : Batch O In₀ Out₀}
  {G : HostedGroup O In₁ Out₁}

/-- The extended batch defers a native member exactly when the native batch defers it. -/
private theorem deferred_inl {m : base.Member} :
    (hostExtend base G).deferred = some (.inl m) ↔ base.deferred = some m := by
  rw [hostExtend_deferred]
  rcases base.deferred with _ | m₀
  · rcases G.deferred with _ | g
    · exact ⟨fun h => (by cases h), fun h => (by cases h)⟩
    · exact ⟨fun h => (by cases h), fun h => (by cases h)⟩
  · exact ⟨fun h => (by cases h; rfl), fun h => (by cases h; rfl)⟩

/-- The extended batch defers a member of the group exactly when the group defers it, when at
most one of the two defers a member. -/
private theorem deferred_inr (hDef : base.deferred = none ∨ G.deferred = none) {m : G.Member} :
    (hostExtend base G).deferred = some (.inr m) ↔ G.deferred = some m := by
  rw [hostExtend_deferred]
  rcases hb : base.deferred with _ | m₀
  · rcases G.deferred with _ | g
    · exact ⟨fun h => (by cases h), fun h => (by cases h)⟩
    · exact ⟨fun h => (by cases h; rfl), fun h => (by cases h; rfl)⟩
  · rw [hDef.resolve_left fun h => by cases hb.symm.trans h]
    exact ⟨fun h => (by cases h), fun h => (by cases h)⟩

/-- The weighted value of a native member in the extended batch: its coefficient times the native
block's idle factor, times its idle factor and its value at the native point. -/
private theorem weight_inl (x : In₀ × In₁) (d : O.Data)
    (r : Fin (hostExtend base G).rounds → F128) (β : (hostExtend base G).Member → F128)
    (m : base.Member) :
    β (.inl m) * ((hostExtend base G).window (.inl m)).idleScale r *
        (hostExtend base G).memberValue x d r (.inl m) =
      β (.inl m) * (MemberWindow.last _ (le_max_left _ G.rounds)).idleScale r *
        (base.window m).idleScale ((MemberWindow.last _ (le_max_left _ G.rounds)).point r) *
        base.memberValue x.1 d ((MemberWindow.last _ (le_max_left _ G.rounds)).point r) m := by
  have scale : ((hostExtend base G).window (.inl m)).idleScale r =
      (MemberWindow.last _ (le_max_left _ G.rounds)).idleScale r *
        (base.window m).idleScale ((MemberWindow.last _ (le_max_left _ G.rounds)).point r) :=
    MemberWindow.idleScale_comp _ _ _
  rw [scale, ← mul_assoc]
  rfl

/-- The weighted value of a member of the group in the extended batch, as for `weight_inl`. -/
private theorem weight_inr (x : In₀ × In₁) (d : O.Data)
    (r : Fin (hostExtend base G).rounds → F128) (β : (hostExtend base G).Member → F128)
    (m : G.Member) :
    β (.inr m) * ((hostExtend base G).window (.inr m)).idleScale r *
        (hostExtend base G).memberValue x d r (.inr m) =
      β (.inr m) * (MemberWindow.last _ (le_max_right base.rounds _)).idleScale r *
        (G.window m).idleScale ((MemberWindow.last _ (le_max_right base.rounds _)).point r) *
        G.toBatch.memberValue x.2 d ((MemberWindow.last _ (le_max_right base.rounds _)).point r)
          m := by
  have scale : ((hostExtend base G).window (.inr m)).idleScale r =
      (MemberWindow.last _ (le_max_right base.rounds _)).idleScale r *
        (G.window m).idleScale ((MemberWindow.last _ (le_max_right base.rounds _)).point r) :=
    MemberWindow.idleScale_comp _ _ _
  rw [scale, ← mul_assoc]
  rfl

/-- The honest residual that the native block receives is the one its own facts describe. -/
private theorem bind_inl (x : In₀ × In₁) (d : O.Data)
    (r : Fin (hostExtend base G).rounds → F128) (β : (hostExtend base G).Member → F128) :
    (base.deferred.bind fun _ => (hostExtend base G).deferred.map fun m =>
        β m * ((hostExtend base G).window m).idleScale r *
          (hostExtend base G).memberValue x d r m) =
      base.deferred.map fun m =>
        β (.inl m) * (MemberWindow.last _ (le_max_left _ G.rounds)).idleScale r *
          (base.window m).idleScale ((MemberWindow.last _ (le_max_left _ G.rounds)).point r) *
          base.memberValue x.1 d ((MemberWindow.last _ (le_max_left _ G.rounds)).point r) m := by
  rcases hb : base.deferred with _ | m
  · rfl
  · rw [deferred_inl.mpr hb]
    exact congrArg some (weight_inl x d r β m)

/-- The honest residual that the group receives is the one its own facts describe. -/
private theorem bind_inr (hDef : base.deferred = none ∨ G.deferred = none) (x : In₀ × In₁)
    (d : O.Data) (r : Fin (hostExtend base G).rounds → F128)
    (β : (hostExtend base G).Member → F128) :
    (G.deferred.bind fun _ => (hostExtend base G).deferred.map fun m =>
        β m * ((hostExtend base G).window m).idleScale r *
          (hostExtend base G).memberValue x d r m) =
      G.toBatch.deferred.map fun m =>
        β (.inr m) * (MemberWindow.last _ (le_max_right base.rounds _)).idleScale r *
          (G.toBatch.window m).idleScale
            ((MemberWindow.last _ (le_max_right base.rounds _)).point r) *
          G.toBatch.memberValue x.2 d
            ((MemberWindow.last _ (le_max_right base.rounds _)).point r) m := by
  change _ = G.deferred.map _
  rcases hg : G.deferred with _ | m
  · rfl
  · rw [(deferred_inr hDef).mpr hg]
    exact congrArg some (weight_inr x d r β m)

/-- **The member facts of a batch extended by a hosted group.** If the native members satisfy
`Batch.MemberFacts`, the group's members satisfy `HostedGroup.MemberFacts`, and at most one of the
two blocks defers a member, then the members of the extended batch satisfy `Batch.MemberFacts`.
The last premise is Rust's rule that a batch defers at most one terminal
(`crates/binary-jolt-verifier/src/stages/engine.rs::verify`, lines 766-778); without it the
extended batch would defer only the native member and read the group's deferred term, which its
facts do not describe. -/
theorem hostExtend_memberFacts (hB : base.MemberFacts) (hE : G.MemberFacts)
    (hDef : base.deferred = none ∨ G.deferred = none) : (hostExtend base G).MemberFacts where
  degree_le x d
    | .inl m, k => (hB.degree_le x.1 d m k).trans <|
        (paddedDegree_last base.degree (le_max_left _ G.rounds) _).symm.trans_le (le_max_left _ _)
    | .inr m, k => (hE.degree_le x.2 d m k).trans <|
        (paddedDegree_last G.degree (le_max_right base.rounds _) _).symm.trans_le
          (le_max_right _ _)
  claim_of_pre x d pre
    | .inl m => hB.claim_of_pre x.1 d pre.1 m
    | .inr m => hE.claim_of_pre x.2 d pre.2 m
  pre_of_claim x d h :=
    ⟨hB.pre_of_claim x.1 d fun m => h (.inl m), hE.pre_of_claim x.2 d fun m => h (.inr m)⟩
  honest_term x d r m pre ndef := match m with
    | .inl m => hB.honest_term x.1 d _ m pre.1 fun h => ndef (deferred_inl.mpr h)
    | .inr m => hE.honest_term x.2 d _ m pre.2 fun h => ndef ((deferred_inr hDef).mpr h)
  honest_post x d r β pre := by
    refine ⟨?_, ?_⟩
    · have post := hB.honest_post x.1 d
        ((MemberWindow.last _ (le_max_left _ G.rounds)).point r)
        (fun m => β (.inl m) * (MemberWindow.last _ (le_max_left _ G.rounds)).idleScale r) pre.1
      rw [← bind_inl] at post
      exact post
    · have post := hE.honest_post x.2 d
        ((MemberWindow.last _ (le_max_right base.rounds _)).point r)
        (fun m => β (.inr m) * (MemberWindow.last _ (le_max_right base.rounds _)).idleScale r)
        pre.2
      erw [← bind_inr hDef] at post
      exact post
  term_of_post x d r β sent residual post m ndef := match m with
    | .inl m => hB.term_of_post x.1 d _ _ sent.1 _ post.1 m fun h => ndef (deferred_inl.mpr h)
    | .inr m => hE.term_of_post x.2 d _ _ sent.2 _ post.2 m fun h =>
        ndef ((deferred_inr hDef).mpr h)
  residual_of_post x d r β sent residual post m hm := match m with
    | .inl m => by
      have hb := deferred_inl.mp hm
      have native := hB.residual_of_post x.1 d _ _ sent.1 _ post.1 m hb
      rw [hb] at native
      exact native.trans (congrArg some (weight_inl x d r β m).symm)
    | .inr m => by
      have hg := (deferred_inr hDef).mp hm
      have group := hE.residual_of_post x.2 d _ _ sent.2 _ post.2 m hg
      rw [hg] at group
      exact group.trans (congrArg some (weight_inr x d r β m).symm)

variable (base G) in
/-- **The error of a batch extended by a hosted group** is `(1 + ∑_j deg_j) / |F|` over the
`N = max n n_h` rounds, where `deg_j` is the larger of the native and the group's padded degrees
in round `j`: `1 / |F|` at the coefficients and `deg_j / |F|` at round `j`. -/
theorem hostExtend_errBound : (hostExtend base G).errBound =
    (1 + ∑ j : Fin (max base.rounds G.rounds),
      ((max (paddedDegree _ base.degree j) (paddedDegree _ G.degree j) : ℕ) : ℝ≥0∞)) /
      Fintype.card F128 := by
  have q : (Fintype.card F128 : NNReal) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
  rw [BatchSpec.errBound]
  simp only [ENNReal.coe_div q, ENNReal.coe_natCast]
  simp only [div_eq_mul_inv, add_mul, one_mul, Finset.sum_mul]
  rfl

/-- **A batch extended by a hosted group is certified** when the native members and the group's
members satisfy their member facts and at most one of the two blocks defers a member, at the
error `hostExtend_errBound`. -/
theorem hostExtend_stage_cert (hB : base.MemberFacts) (hE : G.MemberFacts)
    (hDef : base.deferred = none ∨ G.deferred = none) : (hostExtend base G).stage.Cert :=
  (hostExtend base G).stage_cert (hostExtend_memberFacts hB hE hDef)

/-- **A batch extended by a hosted group, with a side family of the native batch, is certified**,
at the extended batch's errors: the side polynomials, moved to the native rounds at the tail
(`hostExtendSide`), have at most the merged degree in each round. -/
theorem hostExtend_stageWithSide_cert {ι : Type} (hB : base.MemberFacts) (hE : G.MemberFacts)
    (hDef : base.deferred = none ∨ G.deferred = none) (S : base.Side ι) :
    ((hostExtend base G).stageWithSide (hostExtendSide S)).Cert :=
  Batch.stageWithSide_cert (hostExtend_memberFacts hB hE hDef) _

end BinaryJoltQed.Piop.Stages
