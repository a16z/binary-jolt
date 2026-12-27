import BinaryJoltQed.Piop.Stages.Ports.Relations

/-!
# What the bounds member of a straddle port says per record

`PortBounds` is the port member $E_g \sum_\pi \eta_\pi \sum_{f \text{ using } \pi} s_f
\mathrm{Ovf}_{\pi, n_{f,\pi} - 1}$ with target zero
(`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs:216-282`). Here
$\mathrm{Ovf}_{\pi, n-1}$ is the final carry of the base word plus $n - 1$, a sum of products of
one generate read and the propagate reads of the chunks above it
(`crates/binary-jolt-verifier/src/stages/link/pointer/scalar.rs::ScalarPlan::carry_factors`,
lines 206-219), and $E_g$ is $\mathrm{eq}(\tau_P, g)$. The model writes it as
`relation s G .portBounds`: the terms $\eta \cdot \mathrm{eq}(\tau_P, g) \cdot \mathrm{tile}(g)
\cdot \prod \mathrm{carries}_q(g)$, one per carry product $q$.

The input claim of the port draw is that the member's gap, as a polynomial in the draw, is
zero. At the draw that puts $\tau_P$ at a Boolean record $g$ and $\eta$ at one, the gap is minus
the member's summand at $g$. So a vanishing gap says that no selected record overflows: every
record $g$ has $\mathrm{tile}(g) \sum_q \prod \mathrm{carries}_q(g) = 0$.

## Main statements

* `StraddlePort.cubeSum_C_mul_eqColumn_mul`: the sum over the cube of a polynomial times
  $\mathrm{eq}(b, \cdot)$ at a Boolean point $b$ is the polynomial at $b$.
* `StraddlePort.bounds_eq_zero_of_gap`: a vanishing `PortBounds` gap gives the per-record
  identity.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open MvPolynomial
open BinaryJoltQed.Protocol
open BinaryJoltQed.Protocol.EvalContext (mleAt)
open BinaryJoltQed.Verifier.Transcript (F128)

namespace StraddlePort

variable {n : ℕ}

/-- A point on the record variables of a member without a lane is read on the records as it is. -/
theorem comp_recordVar_false (x : Fin (n + false.toNat) → F128) : x ∘ recordVar false = x :=
  funext fun j => congrArg x (Fin.ext (Nat.zero_add j.val))

/-- A cube vertex is the Boolean point of its index. -/
theorem vertex_eq_bits (k : Fin (2 ^ n)) :
    ((![0, 1] : Fin 2 → F128) ∘ finFunctionFinEquiv.symm k) = bits k := by
  funext i
  have h := Exec.bits_finFunctionFinEquiv (F := F128) (finFunctionFinEquiv.symm k) i
  rw [Equiv.apply_symm_apply] at h
  rw [h, Function.comp_apply]
  rcases Fin.exists_fin_two.mp ⟨finFunctionFinEquiv.symm k i, rfl⟩ with e | e <;>
    rw [e] <;> simp

/-- **The equality column at a Boolean point picks out that point**: the sum over the cube of
$a \cdot \mathrm{eq}(b, y) \cdot Q(y)$ is $a \cdot Q(b)$. -/
theorem cubeSum_C_mul_eqColumn_mul (a : F128) (g : Fin (2 ^ n))
    (Q : MvPolynomial (Fin (n + false.toNat)) F128) :
    Hosted.cubeSum (C a * (eqColumn false (bits g) * Q)) = a * eval (bits g) Q := by
  simp only [Hosted.cubeSum, map_mul, eval_C, eval_eqColumn, comp_recordVar_false]
  refine (finFunctionFinEquiv.symm.sum_comp _).symm.trans ?_
  simp only [vertex_eq_bits, eq_bits, ite_mul, one_mul, zero_mul, mul_ite, mul_zero,
    Finset.sum_ite_eq, Finset.mem_univ, ite_true]

/-- A record column read at a Boolean record is its table entry. -/
theorem eval_rename_onePart_bits (f : Fin (2 ^ n) → F128) (g : Fin (2 ^ n)) :
    eval (bits g) (rename (recordVar false) (MLE (onePart f))) = f g := by
  rw [eval_rename, comp_recordVar_false, eval_MLE_onePart, mleAt_bits]

variable {occ : ZicclsmOccupancy} {counts : DrawCounts}

/-- **The draw that reads `PortBounds` at record `g`**: every record point $\tau_P$ at the bits
of `g`, every `η` at one, and every other parameter at zero. -/
def boundsDraw (g : ℕ) (x : DrawIndex occ counts) : F128 :=
  Sum.elim (fun _ => 0) (Sum.elim (fun _ => 0) (Sum.elim
    (fun i => if g.testBit i.val then 1 else 0) (Sum.elim (fun _ => 1) (fun _ => 0)))) x.2

/-- One carry term of `PortBounds`, summed over the cube at `boundsDraw g`, is its summand at
`g`. -/
theorem cubeSum_bounds_term {Field P : Type} (s : OccupiedSlot occ)
    (tile : P → Fin (2 ^ occ.dim s.1) → F128) (p : P)
    (tab : Field → Fin (2 ^ 1) → Fin (2 ^ occ.dim s.1) → F128) (g : Fin (2 ^ occ.dim s.1)) {k : ℕ}
    (f : Fin k → Field) :
    Hosted.cubeSum ((drawTerm (ℓ := false) (D := DrawIndex occ counts) (fun _ => X (etaIdx s))
        (fun _ => (totalDegree_X _).le) true (.pub tile :: reads f)).poly p tab (tauIdx s)
        (boundsDraw g.val)) =
      tile p g * (List.ofFn fun i => tab (f i) 0 g).prod := by
  have hτ : (fun i => boundsDraw (occ := occ) (counts := counts) g.val (tauIdx s i)) = bits g :=
    rfl
  have hη : eval (boundsDraw (occ := occ) (counts := counts) g.val) (X (etaIdx s)) = 1 := by
    rw [eval_X]
    rfl
  simp only [ProductTerm.poly, drawTerm, Bool.cond_true, hτ, hη]
  rw [cubeSum_C_mul_eqColumn_mul, one_mul, List.map_cons, List.prod_cons, map_mul, reads,
    List.map_map, map_list_prod, List.map_map, List.map_ofFn]
  simp only [Function.comp_def, Column.poly, eval_rename_onePart_bits]

/-- The terms of `PortBounds`: one per carry product. -/
theorem relation_portBounds_terms {Field : Type} (s : OccupiedSlot occ)
    (G : Shape Field (counts.cycle s.1) (counts.base s.1)) :
    (relation s G .portBounds).terms = G.carries.map fun q =>
      drawTerm (ℓ := false) (fun _ => X (etaIdx s)) (fun _ => (totalDegree_X _).le) true
        (.pub Publics.tile :: reads q.2) := rfl

/-- The target of `PortBounds` is zero. -/
theorem relation_portBounds_target {Field : Type} (s : OccupiedSlot occ)
    (G : Shape Field (counts.cycle s.1) (counts.base s.1))
    (p : Publics (occ.dim s.1) (counts.cycle s.1) (counts.base s.1)) :
    (relation s G .portBounds).target p = 0 := rfl

/-- A vanishing `PortBounds` gap makes the member's polynomial sum to zero at every draw. -/
theorem cubeSum_eq_zero_of_gap {Field : Type} {s : OccupiedSlot occ}
    {G : Shape Field (counts.cycle s.1) (counts.base s.1)}
    {p : Publics (occ.dim s.1) (counts.cycle s.1) (counts.base s.1)}
    {tab : Field → Fin (2 ^ 1) → Fin (2 ^ occ.dim s.1) → F128}
    (h : (relation s G .portBounds).gap p tab (tauIdx s) = 0) (c : DrawIndex occ counts → F128) :
    Hosted.cubeSum ((relation s G .portBounds).poly p tab (tauIdx s) c) = 0 := by
  have e := congrArg (eval c) h
  rwa [MemberProducts.eval_gap, map_zero, relation_portBounds_target, map_zero, zero_sub,
    neg_eq_zero] at e

/-- The sum over the cube of `PortBounds` is the sum of its carry terms' sums. -/
theorem cubeSum_portBounds_poly {Field : Type} (s : OccupiedSlot occ)
    (G : Shape Field (counts.cycle s.1) (counts.base s.1))
    (p : Publics (occ.dim s.1) (counts.cycle s.1) (counts.base s.1))
    (tab : Field → Fin (2 ^ 1) → Fin (2 ^ occ.dim s.1) → F128) (c : DrawIndex occ counts → F128) :
    Hosted.cubeSum ((relation s G .portBounds).poly p tab (tauIdx s) c) =
      (G.carries.map fun q => Hosted.cubeSum ((drawTerm (ℓ := false) (fun _ => X (etaIdx s))
        (fun _ => (totalDegree_X _).le) true (.pub Publics.tile :: reads q.2)).poly p tab
          (tauIdx s) c)).sum := by
  rw [MemberProducts.poly, cubeSum_list_sum, relation_portBounds_terms, List.map_map,
    List.map_map]
  rfl

/-- **A vanishing `PortBounds` gap says that no selected record overflows**: for every record
`g` of the slot, the tile at `g` times the sum over the carry products of their reads at `g` is
zero. -/
theorem bounds_eq_zero_of_gap {Field : Type} (s : OccupiedSlot occ)
    (G : Shape Field (counts.cycle s.1) (counts.base s.1))
    (p : Publics (occ.dim s.1) (counts.cycle s.1) (counts.base s.1))
    (tab : Field → Fin (2 ^ 1) → Fin (2 ^ occ.dim s.1) → F128)
    (h : (relation s G .portBounds).gap p tab (tauIdx s) = 0) (g : Fin (2 ^ occ.dim s.1)) :
    (G.carries.map fun q => p.tile g * (List.ofFn fun i => tab (q.2 i) 0 g).prod).sum = 0 := by
  refine Eq.trans ?_ ((cubeSum_portBounds_poly s G p tab (boundsDraw g.val)).symm.trans
    (cubeSum_eq_zero_of_gap h _))
  refine congrArg List.sum (List.map_congr_left fun q _ => ?_)
  exact (cubeSum_bounds_term (counts := counts) s Publics.tile p tab g q.2).symm

end StraddlePort

end BinaryJoltQed.Piop.Stages
