import BinaryJoltQed.Piop.Stages.HostedBatchCert
import BinaryJoltQed.Piop.Stages.Ports.StraddleGroup
import ToMathlib.Algebra.MvPolynomial.SchwartzZippel
import ToMathlib.Data.ENNReal.NatCast

/-!
# The straddle port draw and the straddle port group are certified

The draw of the port parameters is sound up to $(M + 1)/|F|$ for every $M \ge 0$. From a false
input claim some member's gap is a nonzero polynomial in the draw, of total degree at most
$m_P + 1 \le M + 1$, and by the Schwartz–Zippel lemma it vanishes at a uniform draw with
probability at most $(M + 1)/|F|$. The output claims ask every member's gap to vanish, so the
other members only lower this probability: no union bound over the members is needed. A family of
capacity one, $m_P = 0$, has no record point and a gap of degree at most one.

The members satisfy `Batch.MemberFacts`: no member defers, the input claims are the members' cube
sums, and the output claims hold exactly when the sent endpoint values are the honest ones, which
give each member its value as its terminal.

The degree of a round of the group is at most $2$ in its first round, which binds only the lane
variable of the families with $m_P = M$, and at most $2 + d + e$ in the others, under Rust's
degree bounds of the members (`StraddlePortModel.DegreeBounds`). Hosted beside a batch of degree
at most two, as `memory.bytecode`'s address batch is, the merged degrees sum to at most
$2 \max(b, M + 1) + M (d + e)$ over the $\max(b, M + 1)$ rounds.

## Main statements

* `prob_eval_eq_zero_le`: the Schwartz–Zippel lemma at a uniform draw.
* `portsDrawStage_cert`: the port draw is certified with error $(M + 1)/|F|$.
* `StraddlePort.card_member`: seven members for loads and eight for stores.
* `StraddlePort.Member.len_of_dim_eq_zero`: at capacity one a member has one round or none.
* `straddlePortGroup_memberFacts`: the port members satisfy `Batch.MemberFacts`.
* `StraddlePortModel.roundDegree_le_of_bounds`: the merged degree of a round.
* `straddlePortGroup_degreeSum`, `hostExtend_straddlePortGroup_errBound_le`: the merged degrees
  of the port group hosted beside a batch of degree two, and the error of the merged batch.
* `StraddlePortModel.endpointsHold_iff`: the output claims are the endpoint claims.

## References

* `crates/binary-jolt-verifier/src/stages/reduce/ports/batch/draws.rs::draw_parameters`
  (lines 33-85) and `parameter_groups` (lines 92-103): the port draw and its relations, one per
  family.
* `crates/binary-jolt-verifier/src/stages/reduce/ports/batch/tests.rs:227-258`
  (`unequal_record_windows_align_at_their_ends`): the members' lane and record
  degree bounds and tail alignment.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive Interaction OracleComp
open BinaryJoltQed.Protocol.EvalContext (mleAt)
open Verifier.Transcript (F128)
open StraddlePort
open scoped ENNReal

/-- **The Schwartz–Zippel lemma at a uniform draw**: a nonzero polynomial of total degree at most
`D` vanishes at a uniform point with probability at most `D / |F|`. -/
theorem prob_eval_eq_zero_le {ι : Type} [Fintype ι] [DecidableEq ι] {p : MvPolynomial ι F128}
    (hp : p ≠ 0) {D : ℕ} (hD : p.totalDegree ≤ D) :
    Pr{let c ← $ᵗ (ι → F128)}[MvPolynomial.eval c p = 0] ≤
      (D : ℝ≥0∞) / Fintype.card F128 := by
  classical
  rw [SampleableType.prEvent_uniformSample]
  refine ENNReal.div_le_div_of_mul_le Fintype.card_pos ?_
  have count := schwartz_zippel_counting p hp (fun _ => Finset.univ) D (Fintype.card F128) hD
    (fun _ => le_rfl)
  simp only [Fintype.piFinset_univ, Finset.card_univ, Finset.prod_const, Fintype.card_fun]
    at count ⊢
  convert count using 3

variable {occ : ZicclsmOccupancy} {counts : DrawCounts} {O : OracleBundle} {In : Type}
  (P : StraddlePortModel occ counts O In)

/-- **The port draw is certified** with error $(M + 1)/|F|$, for every $M \ge 0$. When every
member's gap is the zero polynomial, every draw makes the members' claims true. When some
member's gap is not, its total degree is at most $m_P + 1 \le M + 1$, and the draw makes it
vanish with probability at most $(M + 1)/|F|$ (`prob_eval_eq_zero_le`). -/
theorem portsDrawStage_cert : (portsDrawStage P).Cert := by
  refine drawStage_cert (fun x d c pre m => ?_) fun x d npre => ?_
  · have gap := P.eval_gap x d c m
    rw [pre m, map_zero] at gap
    exact sub_eq_zero.mp gap.symm
  · obtain ⟨m, hm⟩ := not_forall.mp npre
    refine (prEvent_mono _ _ _ fun c (h : P.MembersHold ⟨x, c⟩ d) =>
      (?_ : MvPolynomial.eval c (P.gap x d m) = 0)).trans ?_
    · rw [P.eval_gap, h m, sub_self]
    · exact prob_eval_eq_zero_le hm
        ((P.gap_degree x d m).trans (Nat.add_le_add_right (occ.dim_le_M _) 1))

/-- The error of the port draw. -/
theorem portsDrawStage_errBound :
    (portsDrawStage P).errBound = ((occ.M + 1 : ℕ) : ℝ≥0∞) / Fintype.card F128 :=
  rfl

/-- **Seven port members for loads and eight for stores**, which add `PortWrite`. -/
theorem StraddlePort.card_member :
    Fintype.card (Member occ) = 7 * occ.hasLoad.toNat + 8 * occ.hasStore.toNat := by
  rcases occ with ⟨_ | _, _ | _⟩ <;> rfl

/-- **A family of capacity one**, $m_P = 0$: a member that spans the lane cube has one round,
and the other members have none. -/
theorem StraddlePort.Member.len_of_dim_eq_zero {m : Member occ} (h : occ.dim m.1.1 = 0) :
    m.len = m.1.2.lanes.toNat := by
  rw [Member.len, h, Nat.zero_add]

namespace StraddlePortModel

/-- Each member's degree bound is at most the degree of the round that binds its variable. -/
theorem le_roundDegree (m : Member occ) (k : Fin m.len) :
    P.degree m k ≤ P.roundDegree (m.window.coords k) := by
  refine le_max_of_le_right (le_trans ?_ (Finset.le_sup (Finset.mem_univ m)))
  refine le_trans ?_ (Finset.le_sup (f := fun k' : Fin m.len =>
    if m.window.coords k' = m.window.coords k then P.degree m k' else 0) (Finset.mem_univ k))
  exact (ite_eq_left rfl).ge

/-- A bound on the degree bounds of the variables bound in round `j`, at least one, bounds the
degree of round `j`. -/
theorem roundDegree_le {j : Fin (occ.M + 1)} {B : ℕ} (one : 1 ≤ B)
    (h : ∀ m k, m.window.coords k = j → P.degree m k ≤ B) : P.roundDegree j ≤ B :=
  max_le one (Finset.sup_le fun m _ => Finset.sup_le fun k _ => by
    split_ifs with hk
    exacts [h m k hk, Nat.zero_le _])

/-- **Rust's degree bounds of the straddle port members.** The lane variable of a member that
spans the lane cube has degree at most two: the pushed weight and the head of the one port of
two words, with no mask since the port fills the lane cube. Every record variable has degree at
most $d + e + 2$, for the $d$ cycle chunks and $e$ base chunks of the family's pointers. The
concrete model satisfies it (`StraddlePort.Geometry.degreeBounds`); Rust's test asserts the
record bound and the bound three on lane variables for other port families.
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::plan_access` (lines 131-156),
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/tests.rs:236-245`
-/
structure DegreeBounds (d e : ℕ) : Prop where
  /-- The lane variable of a member that spans the lane cube has degree at most two. -/
  lane : ∀ m k, m.1.2.lanes = true → k.val = 0 → P.degree m k ≤ 2
  /-- Every variable has degree at most $2 + d + e$. -/
  record : ∀ m k, P.degree m k ≤ 2 + d + e

/-- Variable `k` of a member is bound in round $M + 1 − \ell + k$, for a member of `ℓ` rounds. -/
private theorem coords_val (m : Member occ) (k : Fin m.len) :
    (m.window.coords k).val = occ.M + 1 - m.len + k.val :=
  rfl

/-- **The degree of a round of the group**: at most two in the first round, which binds only the
lane variables of the families with $m_P = M$, and at most $2 + d + e$ in the others. -/
theorem roundDegree_le_of_bounds {d e : ℕ} (h : P.DegreeBounds d e) (j : Fin (occ.M + 1)) :
    P.roundDegree j ≤ 2 + if j.val = 0 then 0 else d + e := by
  refine P.roundDegree_le ((Nat.le_succ 1).trans (Nat.le_add_right _ _)) fun m k hk => ?_
  split_ifs with hj
  · have hv := congrArg Fin.val hk
    rw [coords_val] at hv
    have hlt := k.isLt
    have hfull : m.len = occ.M + 1 := by
      have := m.len_le
      omega
    have hlanes : m.1.2.lanes = true := by
      cases hl : m.1.2.lanes with
      | false =>
        rw [Member.len, hl, Bool.toNat_false, Nat.add_zero] at hfull
        have := occ.dim_le_M m.1.1
        omega
      | true => rfl
    exact (h.lane m k hlanes (by omega)).trans (Nat.le_add_right _ _)
  · exact (h.record m k).trans (Nat.add_assoc _ _ _).le

/-- **The output claims are the endpoint claims**: every endpoint field's table at the output's
earlier points and port draw, read at its family's record point and, on lane and records, at the
lane coordinate, is the sent value. -/
theorem endpointsHold_iff (y : Endpoints counts P.Key P.Field) (d : O.Data) :
    P.EndpointsHold y d ↔ ∀ s f, y.values s f = endpointRead (P.lane s f)
      (lanePoint y.point s.1) (recordPoint y.point s.1) (P.table y.key y.draw s f d) :=
  Iff.rfl

end StraddlePortModel

/-- **The straddle port members satisfy `MemberFacts`.** No member defers. The input claims are
the members' cube sums. The output claims hold exactly when the sent endpoint values are the
tables at the input's earlier points read at the record points and lane coordinates, and these
give each member its value at the batch point as its terminal (`StraddlePortModel.term_honest`). -/
theorem straddlePortGroup_memberFacts : (straddlePortGroup P).MemberFacts :=
  .ofHonest _ rfl (fun _ _ => Iff.rfl)
    (fun _ _ _ _ _ _ => ⟨fun h s f => congrFun (congrFun h s) f,
      fun h => funext fun s => funext fun f => h s f⟩)
    (fun x d m k => (P.degree_le x d m k).trans (P.le_roundDegree m k))
    (fun x d r m => P.term_honest x d r m)

/-- The sum over `N` rounds of two, plus `c` in the last `M`, is $2N + Mc$. -/
private theorem sum_tail (N M c : ℕ) (h : M ≤ N) :
    ∑ j : Fin N, (2 + if N - M ≤ j.val then c else 0) = 2 * N + M * c := by
  rw [Fin.sum_univ_eq_sum_range (fun i => 2 + if N - M ≤ i then c else 0) N]
  obtain ⟨a, rfl⟩ : ∃ a, N = a + M := ⟨N - M, by omega⟩
  rw [Finset.sum_range_add]
  have first : ∑ x ∈ Finset.range a, (2 + if a + M - M ≤ x then c else 0) =
      ∑ _x ∈ Finset.range a, 2 :=
    Finset.sum_congr rfl fun x hx => by
      rw [ite_eq_right (by rw [Finset.mem_range] at hx; omega), Nat.add_zero]
  have second : ∑ x ∈ Finset.range M, (2 + if a + M - M ≤ a + x then c else 0) =
      ∑ _x ∈ Finset.range M, (2 + c) :=
    Finset.sum_congr rfl fun x _ => by rw [ite_eq_left (by omega)]
  simp only [first, second, Finset.sum_const, Finset.card_range, smul_eq_mul]
  ring

/-- A round of the port group's block, past its offset, has degree at most two plus `c` in the
last `M` rounds. -/
private theorem tail_le (N M j c : ℕ) (hN : M + 1 ≤ N) (hj : N - (M + 1) ≤ j) :
    (2 + if j - (N - (M + 1)) = 0 then 0 else c) ≤ 2 + if N - M ≤ j then c else 0 := by
  split_ifs <;> omega

variable {In₀ Out₀ : Type}

/-- **The merged degrees of the port group hosted beside a batch of degree at most two** sum to
at most $2 \max(b, M + 1) + M (d + e)$ over the $\max(b, M + 1)$ rounds, for a batch of `b`
rounds. Every round has degree at most two but the last $M$, which bind the record variables
of a family with $m_P = M$ and have degree at most $2 + d + e$. -/
theorem straddlePortGroup_degreeSum {d e : ℕ} (base : Batch O In₀ Out₀)
    (hb : ∀ j, base.degree j ≤ 2) (h : P.DegreeBounds d e) :
    ∑ j : Fin (max base.rounds (occ.M + 1)),
        max (paddedDegree _ base.degree j) (paddedDegree _ (straddlePortGroup P).degree j) ≤
      2 * max base.rounds (occ.M + 1) + occ.M * (d + e) := by
  rw [← sum_tail _ occ.M (d + e) (le_max_of_le_right (Nat.le_succ _))]
  refine Finset.sum_le_sum fun j _ => max_le ?_ ?_
  · unfold paddedDegree
    split
    · exact (hb _).trans (Nat.le_add_right _ _)
    · exact (Nat.le_succ 1).trans (Nat.le_add_right _ _)
  · unfold paddedDegree
    split
    · rename_i hj
      exact (P.roundDegree_le_of_bounds h _).trans
        (tail_le _ _ _ _ (le_max_right base.rounds (occ.M + 1)) hj)
    · exact (Nat.le_succ 1).trans (Nat.le_add_right _ _)

/-- **The error of the port group hosted beside a batch of degree at most two** is at most
$(1 + 2 \max(b, M + 1) + M (d + e))/|F|$. -/
theorem hostExtend_straddlePortGroup_errBound_le {d e : ℕ} (base : Batch O In₀ Out₀)
    (hb : ∀ j, base.degree j ≤ 2) (h : P.DegreeBounds d e) :
    (hostExtend base (straddlePortGroup P)).errBound ≤
      ((1 + (2 * max base.rounds (occ.M + 1) + occ.M * (d + e)) : ℕ) : ℝ≥0∞) /
        Fintype.card F128 := by
  rw [hostExtend_errBound, div_eq_mul_inv, div_eq_mul_inv]
  gcongr
  exact_mod_cast Nat.add_le_add_left (straddlePortGroup_degreeSum P base hb h) 1

end BinaryJoltQed.Piop.Stages
