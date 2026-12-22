import BinaryJoltQed.Piop.Reduce.Ports.Defs.Ported.FromDescriptor
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Ported.Lawful

/-!
# The members of a descriptor's family read the draws with low degree

The port reduction's soundness needs each family's contract lawful. For a ported family that
reduces to `PortedFamily.PartsLawful`: read the draws affinely, and each claim gap of the
members without the residual term has degree at most the family's ledger charge. This file
proves it for the family of any descriptor, with no premise.

The degrees of the four gaps, as polynomials in the draws, are these.
* `PortAccess`: zero, since the access member reads no late draw.
* `PortWrite` without the residual term: one, since it reads $\mu$ linearly.
* `PortBounds`: $|\tau_P| + 1$, the equality factor $\mathrm{eq}(\tau_P, g)$ times $\eta_\pi$.
* `PortOneHot`: $|\tau_P| + 1$, the equality factor times a sum linear in the mirror draws.
The charge is at least $|\tau_P| + 1$: the record point charges $|\tau_P|$ and the group of
$\mu$ and $\mu'$ charges one.

## Main statements

* `cubeSum_formulaPolynomial`: the cube sum of a formula member's summand.
* `PortedDescriptor.ofDescriptor_partsLawful`: the parts of a descriptor's family are lawful.
* `PortedDescriptor.ofDescriptor_contract_lawful`: so its contract is lawful.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Ports.Ported

open Interactive Verifier.Transcript MvPolynomial
open General
open Integer.Records.DrawProof (Low)

variable {O : OracleBundle} {S : Type}

/-- A function equal to a low one is low. -/
theorem low_of_eq {m d : ℕ} {f g : (Fin m → F128) → F128} (low : Low d f)
    (eq : ∀ x, f x = g x) : Low d g :=
  funext eq ▸ low

/-- **The cube sum of a formula's summand** is the sum over the cube of the formula, evaluated
at the columns' values there. -/
theorem cubeSum_formulaPolynomial {n : ℕ} {Read : Type}
    (column : Read → MvPolynomial (Fin n) F128) (formula : MvPolynomial (Read ⊕ Fin n) F128) :
    Hosted.cubeSum (formulaPolynomial column formula) =
      ∑ vertex : Fin n → Fin 2, eval (Sum.elim
        (fun read => eval ((![0, 1] : Fin 2 → F128) ∘ vertex) (column read))
        ((![0, 1] : Fin 2 → F128) ∘ vertex)) formula := by
  unfold Hosted.cubeSum formulaPolynomial
  refine Finset.sum_congr rfl fun vertex _ => ?_
  induction formula using MvPolynomial.induction_on with
  | C a => simp
  | add p q hp hq => simp only [map_add, hp, hq]
  | mul_X p i hp =>
    cases i with
    | inl read => simp only [map_mul, hp, eval_X, Sum.elim_inl, aeval_X]
    | inr round => simp only [map_mul, hp, eval_X, Sum.elim_inr, aeval_X]

/-- **A formula low in the draws has a low cube sum**: if every evaluation of the formula is a
polynomial of degree at most `d` in the draws, so is the cube sum of its summand. -/
theorem low_cubeSum_formula {m n d : ℕ} {Read : Type} (column : Read → MvPolynomial (Fin n) F128)
    (formula : (Fin m → F128) → MvPolynomial (Read ⊕ Fin n) F128)
    (low : ∀ value, Low d fun x => eval value (formula x)) :
    Low d fun x => Hosted.cubeSum (formulaPolynomial column (formula x)) := by
  simp only [cubeSum_formulaPolynomial]
  exact Low.sum _ fun _ => low _

/-- **The charge of a ported family is at least $|\tau_P| + 1$**: the record point charges its
length, and the group of $\mu$ and $\mu'$ charges one. -/
theorem tau_succ_le_familyCharge (protects : Bool) (tau bounds mirror : ℕ) :
    tau + 1 ≤ familyCharge (portedGroups protects tau bounds mirror) := by
  simp only [familyCharge, portedGroups, List.flatMap_cons, List.flatMap_nil, Ledger.group,
    Ledger.GroupKind.len]
  split_ifs <;> simp_all [Ledger.GroupKind.loss]
  omega

namespace PortedDescriptor

variable (descriptor : PortedDescriptor O S) {m : ℕ} (slice : (Fin m → F128) → descriptor.Draws)
  (affine : ∀ index, Low 1 fun x => slice x index)

include affine

/-- The equality factor $\mathrm{eq}(\tau_P, g)$ has degree $|\tau_P|$ in the draws. -/
theorem low_eval_recordEqualityFactor (value : descriptor.RecordRead ⊕ Fin descriptor.recordBits →
    F128) :
    Low descriptor.recordBits fun x => eval value (descriptor.recordEqualityFactor (slice x)) := by
  simp only [recordEqualityFactor, publicFactor, equalityPolynomial, Protocol.eq, eval_rename,
    map_prod, map_add, map_one, eval_C, eval_X, Function.comp_apply, recordPoint]
  exact Low.product fun i => ((Low.const 1).add (affine _)).add (Low.const _)

/-- The write formula without the residual term is affine in the draws: it reads $\mu$ once. -/
theorem low_eval_writeFormula
    (value : descriptor.GridRead ⊕ Fin (descriptor.laneBits + descriptor.recordBits) → F128) :
    Low 1 fun x => eval value (descriptor.writeFormula (slice x)) := by
  unfold writeFormula
  simp only [map_sum]
  refine Low.sum _ fun f => Low.sum _ fun π => ?_
  split_ifs
  · exact low_of_eq (((affine descriptor.muIndex).scale (eval value
      (readVariable (.selector f) * readVariable (.word f π) * descriptor.cyclePrefix .read *
        descriptor.headSum π))).add (Low.const (eval value
      (readVariable (.selector f) * readVariable (.word f π) * descriptor.cyclePrefix .value *
        descriptor.headSum π)))) fun x => by
      simp only [map_mul, map_add, eval_C]
      ring
  · simp only [add_zero]
    exact Low.const _
  · simp only [map_zero]
    exact Low.const _

/-- The write target $WA_P(a_{\rm ram}, b, r_5) + \mu\, WA_P(a_{\rm ram}, b, r_4)$ is affine in
the draws. -/
theorem low_writeTarget (statement : S) :
    Low 1 fun x => descriptor.writeTarget statement (slice x) := by
  unfold writeTarget
  split_ifs
  · exact (Low.const _).add ((affine _).scale _)
  · exact Low.const _

/-- The bounds formula has degree $|\tau_P| + 1$ in the draws: $\eta_\pi$ times the equality
factor. -/
theorem low_eval_boundsFormula (value : descriptor.RecordRead ⊕ Fin descriptor.recordBits → F128) :
    Low (descriptor.recordBits + 1) fun x => eval value (descriptor.boundsFormula (slice x)) := by
  unfold boundsFormula
  simp only [map_sum]
  refine Low.sum _ fun f => Low.sum _ fun π => ?_
  split_ifs
  · simp only [map_sum]
    refine Low.sum _ fun product => ?_
    have low := ((descriptor.low_eval_recordEqualityFactor slice affine value).mul
      (affine (descriptor.etaIndex π))).scale (eval value
        (readVariable (.selector f) * ∏ factor, readVariable (.carry f π product factor)))
    exact low_of_eq low fun x => by
      simp only [map_mul, eval_C]
      ring
  · simp only [map_zero]
    exact Low.const _

/-- The mirror weight $\beta_u$ is affine in the draws. -/
theorem low_mirrorWeight (π : Fin descriptor.ports) (u : Fin (descriptor.baseChunks π)) :
    Low 1 fun x => descriptor.mirrorWeight (slice x) π u := by
  unfold mirrorWeight
  split_ifs
  · exact affine _
  · exact Low.const _

/-- The mirror constant is affine in the draws. -/
theorem low_mirrorConstant (statement : S) (π : Fin descriptor.ports) :
    Low 1 fun x => descriptor.mirrorConstant statement π fun k => slice x (descriptor.mirrorIndex k) := by
  unfold mirrorConstant
  refine Low.sum _ fun u => ?_
  split_ifs
  · exact (affine _).scale _
  · exact Low.const _

/-- The one-hot formula has degree $|\tau_P| + 1$ in the draws: the equality factor times a
sum linear in the mirror draws. -/
theorem low_eval_oneHotFormula (statement : S)
    (value : descriptor.RecordRead ⊕ Fin descriptor.recordBits → F128) :
    Low (descriptor.recordBits + 1) fun x =>
      eval value (descriptor.oneHotFormula statement (slice x)) := by
  unfold oneHotFormula
  simp only [map_sum]
  refine Low.sum _ fun π => ?_
  have inner : Low 1 fun x => eval value
      ((∑ u, C (descriptor.mirrorWeight (slice x) π u) * readVariable (.direct π u) *
          readVariable (.mirror π u) +
        C (descriptor.mirrorConstant statement π fun k => slice x (descriptor.mirrorIndex k)) +
        if descriptor.basePadded π then
          readVariable (.padding π) + ∑ f ∈ descriptor.paddingFlavours π,
            readVariable (.padding π) * readVariable (.selector f)
        else 0 : descriptor.RecordFormula)) := by
    simp only [map_add, map_sum, map_mul, eval_C]
    refine ((Low.sum _ fun u => ?_).add (descriptor.low_mirrorConstant slice affine statement π)).add
      (Low.const _)
    exact low_of_eq ((descriptor.low_mirrorWeight slice affine π u).scale
      (eval value (readVariable (.direct π u)) * eval value (readVariable (.mirror π u))))
      fun x => by ring
  have low := (descriptor.low_eval_recordEqualityFactor slice affine value).mul inner
  exact low_of_eq low fun x => by simp only [map_mul]

omit affine

/-- **The parts of a descriptor's family are lawful**: with the draws read affinely, each claim
gap of the members without the residual term has degree at most the family's charge. There is
no premise: the degrees are zero, one and $|\tau_P| + 1$, within the charge. -/
theorem ofDescriptor_partsLawful (laws : descriptor.DegreeLaws) :
    (PortedFamily.ofDescriptor descriptor laws).PartsLawful := by
  intro statement first data n slice affine index
  have charge := tau_succ_le_familyCharge descriptor.protects descriptor.recordBits
    descriptor.ports descriptor.mirrorDraws
  simp only [PortedFamily.ofDescriptor, PortedFamily.writePart, List.singleton_append,
    List.map_cons, List.map_nil]
  match index with
  | 0 =>
    simp only [List.getD_cons_zero]
    exact Low.const _
  | 1 =>
    simp only [List.getD_cons_succ, List.getD_cons_zero]
    exact ((low_cubeSum_formula (descriptor.gridColumnOf data)
      (fun x => descriptor.writeFormula (slice x))
      (descriptor.low_eval_writeFormula slice affine)).sub
      (descriptor.low_writeTarget slice affine statement)).mono
      ((Nat.le_add_left 1 _).trans charge)
  | 2 =>
    simp only [List.getD_cons_succ, List.getD_cons_zero]
    exact ((low_cubeSum_formula (descriptor.recordColumnOf data)
      (fun x => descriptor.boundsFormula (slice x))
      (descriptor.low_eval_boundsFormula slice affine)).sub (Low.const 0)).mono charge
  | 3 =>
    simp only [List.getD_cons_succ, List.getD_cons_zero]
    exact ((low_cubeSum_formula (descriptor.recordColumnOf data)
      (fun x => descriptor.oneHotFormula statement (slice x))
      (descriptor.low_eval_oneHotFormula slice affine statement)).sub (Low.const 0)).mono charge
  | k + 4 =>
    simp only [List.getD_cons_succ, List.getD_nil]
    exact Low.const _

/-- **The contract of a descriptor's family is lawful**, with no premise beyond the degree laws
that build the family.

`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/draws.rs:105`
(`family_parameter_groups`) -/
theorem ofDescriptor_contract_lawful (laws : descriptor.DegreeLaws) :
    (PortedFamily.ofDescriptor descriptor laws).contract.Lawful :=
  (PortedFamily.ofDescriptor descriptor laws).contract_lawful
    (descriptor.ofDescriptor_partsLawful laws)

end PortedDescriptor

end BinaryJoltQed.Piop.Reduce.Ports.Ported
