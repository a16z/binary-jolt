import BinaryJoltQed.Piop.Router.Slots.Proofs.GatherSoundness
import ArkLib.Interactive.Choreo.Lift

/-!
# Round-by-round soundness of a lifted script that carries claims

A stage of a larger protocol reads some of the claims in scope and leaves the others untouched.
ArkLib runs such a stage with `Choreo.liftContext`, and `Choreo.liftContext_rbrSoundnessUsing`
transfers round-by-round soundness to the lifted script when the lift's statement lens is sound
(`StatementLens.IsSound`). That condition asks every outer statement outside the outer language
to project outside the inner language. A lift that carries a claim the stage does not check
breaks it: when the stage's own claim is true and a carried claim is false, the outer statement
is false and its projection is true.

The lifted script is still round-by-round sound. When a carried claim is false and the script
keeps the committed data, the carried claim is still false at the end, so the verifier never
accepts a true output. When every carried claim is true, the stage's own claim is false and the
stage's soundness applies. This file proves that statement, `rbrSoundness_liftContext_carry`.

## Main statements

* `checked_liftContext`: a soundness tree of a script at the projected statement is one of the
  lifted script.
* `rbrSoundness_liftContext_carry`: round-by-round soundness of a lifted script whose lift
  carries claims about the committed data.

## Implementation notes

The statement belongs upstream, next to `Choreo.liftContext_rbrSoundnessUsing`
(`ArkLib/Interactive/Choreo/Lift.lean`). The proof goes through the soundness trees of
`Router.Slots.Checked`, which is where this library builds them from a state function.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive Interaction OracleComp
open Router.Slots (Checked)
open scoped ENNReal

variable {O : OracleBundle} {In Out X Y : Type} {p : OracleProtocolSpec}
  [Choreo.HasUniformChallenges p]

/-- **A soundness tree survives a lift.** A tree for the script `s` at the projected statement
`L.proj x` is a tree for the lifted script at `x`, for any output test `post'` whose truth at a
lifted output gives `post` at the inner output. -/
theorem checked_liftContext {s : Choreo.OracleScript In O Out O p Unit Unit}
    {L : Choreo.ContextLift X In Y Out O O Unit Unit Unit Unit} {x : X} {d : O.Data}
    {state : Prop} {post : Out → O.Data → Prop} {post' : Y → O.Data → Prop}
    {ε : ChallengeNode oracleRoles p → ℝ≥0∞}
    (h : Checked (s (L.proj x)) ((L.oracles x).f d) state post ε)
    (finish : ∀ y e, post' (L.lift x y) e → post y e) :
    Checked (Choreo.liftContext s L x) d state post' ε := by
  obtain ⟨tree⟩ := h
  refine ⟨tree.weaken id fun tr accept => ?_⟩
  rw [Choreo.eval_liftContext] at accept
  exact ⟨accept.1, finish _ _ accept.2⟩

/-- **Round-by-round soundness of a lift that carries claims.** Let the script `s` keep the
committed data and be round-by-round sound from the claims `pre` to the claims `post`, with error
`ε`. Let the lift `L` read the same committed data and carry the claims `carried` of the outer
statement: the outer input claims `pre'` hold when `pre` holds of the projection and `carried`
holds, and the outer output claims `post'` of a lifted output give `post` and `carried`. Then the
lifted script is round-by-round sound from `pre'` to `post'`, with the same error.

The premise `keeps` is needed: a script that could replace the committed data could turn a false
carried claim into a true one. -/
theorem rbrSoundness_liftContext_carry {s : Choreo.OracleScript In O Out O p Unit Unit}
    {L : Choreo.ContextLift X In Y Out O O Unit Unit Unit Unit} {pre : In → O.Data → Prop}
    {post : Out → O.Data → Prop} {pre' : X → O.Data → Prop} {post' : Y → O.Data → Prop}
    {ε : ChallengeNode oracleRoles p → ℝ≥0∞} (carried : X → O.Data → Prop)
    (sound : (Choreo.oracleVerifier s).rbrSoundness {z | pre z.1 z.2} {z | post z.1 z.2} ε)
    (keeps : ∀ x d tr, ((s x).eval d tr).2.2 = d) (data : ∀ x d, (L.oracles x).f d = d)
    (start : ∀ x d, pre (L.proj x) d → carried x d → pre' x d)
    (finish : ∀ x y d, post' (L.lift x y) d → post y d ∧ carried x d) :
    (Choreo.oracleVerifier (Choreo.liftContext s L)).rbrSoundness {z | pre' z.1 z.2}
      {z | post' z.1 z.2} ε :=
  Checked.sound fun x d => by
    by_cases holds : carried x d
    · refine checked_liftContext (Checked.of_sound sound (state := pre' x d) ?_ fun _ h => h)
        fun y e h => (finish x y e h).1
      intro h
      rw [Set.mem_ofPred_eq, data] at h
      exact start x d h holds
    · refine Checked.impossible fun tr accept => holds ?_
      have same := keeps (L.proj x) ((L.oracles x).f d) tr
      rw [data] at same
      rw [Choreo.eval_liftContext, data, same] at accept
      exact (finish x _ d accept).2

end BinaryJoltQed.Piop.Stages
