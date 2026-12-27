import BinaryJoltQed.Piop.Stages.HostedBatchCert
import BinaryJoltQed.Piop.Stages.Configured.Cycle.Gather

/-!
# The gather member of `router.cycles` is certified

The gather member satisfies its member facts: its input claim is the cube sum of
$\sum_k \tilde W_k \tilde V_k$, which has degree at most two in each cycle variable, and its
terminal at the true cells is the polynomial's value at the cycle point. So a native batch hosted
with it is certified when the native members satisfy theirs (`CycleGather.stage_cert`). When the
native batch has $t$ rounds of degree five, a group of $t$ rounds of degree at most five keeps
every round at degree five, and the error is $(5t + 1)/|F|$ (`hostExtend_errBound_five`): one
coefficient per member, then $t$ rounds, as Rust's `engine::verify` draws them.

## Main results

* `cubeSum_fintype_sum`: the cube sum of a finite sum of polynomials.
* `CycleGather.group_memberFacts`: the member facts of the gather member.
* `CycleGather.stage_cert`: the hosted stage is certified.
* `hostExtend_errBound_five`: the error of a degree-five native batch hosted with a group of the
  same rounds and degree at most five.

## References

* `crates/binary-jolt-verifier/src/stages/engine.rs::verify` (lines 706-760): one coefficient per
  member, then the rounds.
* `crates/binary-jolt-verifier/src/bitz/bridge/gather.rs:145`: `CYCLE_DEGREE = 2`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive
open BinaryJoltQed.Protocol
open BinaryJoltQed.Protocol.EvalContext (mleAt)
open BinaryJoltQed.Verifier.Transcript (F128)
open scoped ENNReal

/-- The sum over the cube of a finite sum of polynomials is the sum of their sums. -/
theorem cubeSum_fintype_sum {n : ℕ} {κ : Type} [Fintype κ] (p : κ → MvPolynomial (Fin n) F128) :
    Hosted.cubeSum (∑ s, p s) = ∑ s, Hosted.cubeSum (p s) := by
  simp only [Hosted.cubeSum, map_sum]
  exact Finset.sum_comm

namespace CycleGather

variable {O : OracleBundle} {Γ : Type} {t : ℕ} (G : CycleGather O Γ t)

/-- **The gather polynomial sums over the cube** to the sum that the gather member reduces. -/
theorem cubeSum_summand (y : Γ) (d : O.Data) :
    Hosted.cubeSum (G.summand y d) = G.cubeTotal y d := by
  rw [summand, cubeSum_fintype_sum]
  simp only [cubeSum_onePartProd, List.map_cons, List.map_nil, List.prod_cons, List.prod_nil,
    mul_one, cubeTotal]

/-- The gather polynomial has degree at most two in each cycle variable. -/
theorem degreeOf_summand_le (y : Γ) (d : O.Data) (k : Fin t) : (G.summand y d).degreeOf k ≤ 2 :=
  (MvPolynomial.degreeOf_sum_le _ _ _).trans
    (Finset.sup_le fun _ _ => degreeOf_onePartProd_le _ k)

/-- **The terminal at the true cells** is the gather polynomial's value at the cycle point. -/
theorem eval_summand (y : Γ) (d : O.Data) (r : Fin t → F128) :
    G.term y (G.honestWeights y r d) (G.honestWords y r d) =
      MvPolynomial.eval r (G.summand y d) := by
  simp only [term, honestWeights, G.wordAt_honest, summand, map_sum, eval_onePartProd,
    List.map_cons, List.map_nil, List.prod_cons, List.prod_nil, mul_one]

/-- **The member facts of the gather member**: its input claim is its cube sum, it has degree
at most two, its terminal at the true cells is its value at $r_3$, and its output claims are that
the sent weights and cells are true. -/
theorem group_memberFacts (claim : Γ → F128) : (G.group claim).MemberFacts :=
  Batch.MemberFacts.ofHonest _ rfl
    (fun y d => ⟨fun h _ => h.trans (G.cubeSum_summand y d).symm,
      fun h => (h ()).trans (G.cubeSum_summand y d)⟩)
    (fun _ _ _ _ _ _ => Prod.ext_iff)
    (fun y d _ k => G.degreeOf_summand_le y d k)
    (fun y d r _ => G.eval_summand y d r)

variable {G} in
/-- **A native batch hosted with the gather member is certified** when the native members
satisfy their member facts: the gather member defers nothing. -/
theorem stage_cert {NIn NOut : Type} {N : Batch O NIn NOut} {ι : Type} (S : N.Side ι)
    (claim : Γ → F128) (hN : N.MemberFacts) : (G.stage N S claim).Cert :=
  hostExtend_stageWithSide_cert hN (G.group_memberFacts claim) (.inr rfl) S

end CycleGather

/-- **The error of a degree-five native batch hosted with a group** of the same $t$ rounds and
degree at most five is $(5t + 1)/|F|$: $1/|F|$ at the coefficients and $5/|F|$ at each round,
whose merged degree is the native five. -/
theorem hostExtend_errBound_five {O : OracleBundle} {In₀ Out₀ In₁ Out₁ : Type} {t : ℕ}
    (N : Batch O In₀ Out₀) (H : HostedGroup O In₁ Out₁) (rounds : N.rounds = t)
    (degree : ∀ j, N.degree j = 5) (hostRounds : H.rounds = t)
    (hostDegree : ∀ j, H.degree j ≤ 5) :
    (hostExtend N H).errBound = ((5 * t + 1 : ℕ) : ℝ≥0∞) / Fintype.card F128 := by
  have merged (j : Fin (max N.rounds H.rounds)) :
      max (paddedDegree _ N.degree j) (paddedDegree _ H.degree j) = 5 := by
    have native : max N.rounds H.rounds - N.rounds = 0 := by
      rw [hostRounds, rounds, max_self, Nat.sub_self]
    have hosted : max N.rounds H.rounds - H.rounds = 0 := by
      rw [hostRounds, rounds, max_self, Nat.sub_self]
    unfold paddedDegree
    rw [dite_eq_left (native ▸ Nat.zero_le _), dite_eq_left (hosted ▸ Nat.zero_le _), degree]
    exact max_eq_left (hostDegree _)
  rw [hostExtend_errBound]
  simp only [merged, Finset.sum_const, Finset.card_univ, Fintype.card_fin, hostRounds, rounds,
    max_self, nsmul_eq_mul, Nat.cast_ofNat]
  push_cast [div_eq_mul_inv]
  ring

end BinaryJoltQed.Piop.Stages
