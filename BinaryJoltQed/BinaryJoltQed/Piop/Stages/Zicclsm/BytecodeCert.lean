import BinaryJoltQed.Piop.Stages.HostedBatchCert
import BinaryJoltQed.Piop.Stages.Keeps
import BinaryJoltQed.Piop.Stages.Memory.BytecodeCert
import BinaryJoltQed.Piop.Stages.Ports.StraddleGroupCert
import BinaryJoltQed.Piop.Stages.Zicclsm.Bytecode

/-!
# Certificate of `memory.bytecode` for `RV64I_Zicclsm`

The mask-2 stage is certified (`memoryBytecodeZicclsmStage_cert`), with the errors of the RV64I
stage when no straddle family is declared and those of the port draw and the port members on top
when one is.

* **The halt check** adds no error: it passes exactly when the final row is the claimed halt
  under the mask-2 selector (`zicclsmHaltCheck_iff`).
* **The draw of `γ`** charges `1 / |F|`: the claim after the draw is affine in `γ`, and the
  straddle code term is one more coordinate of `γ`.
* **The port draw** charges `(M + 1) / |F|` (`portsDrawStage_cert`), and it keeps the address
  claims beside it.
* **The address batch** charges `(1 + ∑_j deg_j) / |F|`: `2 b + 1` alone, and at most
  `1 + 2 max(b, M + 1) + M (d + e)` with the port members under the degree bounds `d`, `e` of the
  port model (`hostExtend_straddlePortGroup_errBound_le`).

## Main statements

* `memoryBytecodeZicclsmStage_cert`: the stage is certified.
* `memoryBytecodeZicclsmPlainStage_errBound`: with no family, the error is `(2b + 2) / |F|`, the
  error of the RV64I stage (`memoryBytecodeZicclsmPlainStage_errBound_eq`).
* `memoryBytecodeZicclsmHostedStage_errBound_le`: with a family, the error is at most
  `(M + 3 + 2 max(b, M + 1) + M (d + e)) / |F|`.

## References

* `crates/binary-jolt-verifier/src/verifier/memory/stream.rs:106-241`: the order of the halt
  check, the draw of `γ`, the port draw and the fused batch.
* `crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::verify`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive Interaction OracleComp
open MvPolynomial (C eval)
open BinaryJoltQed.Protocol
open BinaryJoltQed.Protocol.EvalContext (mleAt)
open BinaryJoltQed.Protocol.Tables (BytecodeGroup)
open BinaryJoltQed.Verifier.Transcript (F128)
open StraddlePort
open scoped ENNReal

variable {adm : ZicclsmAdmitted}

namespace ZicclsmBytecode

/-- **The polynomial of the batch sums over the rows to the combined true values**. -/
theorem cubeSum_summand (x : ZicclsmBytecodeInput adm) (γ : ZicclsmBytecodeTerm adm → F128)
    (bits : adm.layout.BitTable) :
    Hosted.cubeSum (summand x γ bits) = ∑ t, γ t * trueValue x bits t := by
  simp only [summand, Hosted.cubeSum, map_sum, map_mul, MvPolynomial.eval_C]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun t _ => ?_
  rw [← Finset.mul_sum]
  have h := cubeSum_onePartProd [row x t, table x bits t]
  simp only [Hosted.cubeSum, List.map_cons, List.map_nil, List.prod_cons, List.prod_nil,
    mul_one] at h
  rw [h, trueValue]

/-- Only the membership term has no cycle-weight group. -/
private theorem group_eq_none {t : ZicclsmBytecodeTerm adm} :
    group t = none ↔ t = .inl .kappa := by
  rcases t with t | t
  · cases t <;> simp only [group, Sum.elim_inl, BytecodeTerm.group, reduceCtorEq, Sum.inl.injEq,
      iff_self]
  · simp only [group, Sum.elim_inr, reduceCtorEq]

/-- The extension of `eq(f, ·)` at `a` is `eq(f, a)`. -/
private theorem mleAt_eqFinal (a : Fin adm.layout.logKBytecode → F128) :
    mleAt a (fun k => eqFinalAt (adm := adm) (bits k)) = eqFinalAt a := by
  unfold eqFinalAt
  split
  · exact mleAt_eq a _
  · exact mleAt_const a 0

/-- **Term `t` at the address point, split by group**: its value is its group's share of
`∑_e h_e R̃_e(a)`, plus the membership term when `t = κ`. -/
private theorem term_split (x : ZicclsmBytecodeInput adm) (γ : ZicclsmBytecodeTerm adm → F128)
    (a : Fin adm.layout.logKBytecode → F128) (bits : adm.layout.BitTable)
    (t : ZicclsmBytecodeTerm adm) :
    γ t * (mleAt a (row x t) * mleAt a (table x bits t)) =
      (∑ e, if group t = some e then
          γ t * mleAt a (row x t) * mleAt a (readTable x bits e) else 0) +
      if t = .inl .kappa then γ (.inl .kappa) * eqFinalAt a * variantColumnSum a else 0 := by
  cases h : group t with
  | some e =>
    have ne : t ≠ .inl .kappa := fun eq => by rw [eq] at h; exact nomatch h
    simp only [table, h, Option.some.injEq, Finset.sum_ite_eq, Finset.mem_univ, ite_true,
      ne, ite_false, add_zero, mul_assoc]
  | none =>
    obtain rfl := group_eq_none.mp h
    simp only [h, reduceCtorEq, ite_false, Finset.sum_const_zero, ite_true, zero_add, table, row,
      Sum.elim_inl, nativeRow, mleAt_eqFinal, mul_assoc]
    exact congrArg (fun s => γ (.inl .kappa) * (eqFinalAt a * s)) (mleAt_sum a _)

/-- The true address claim gives the member its value at the batch point as its term. -/
private theorem term_honest (x : ZicclsmBytecodeInput adm) (γ : ZicclsmBytecodeTerm adm → F128)
    (a : Fin adm.layout.logKBytecode → F128) (bits : adm.layout.BitTable) :
    eval a (summand x γ bits) =
      trueAddressClaim x γ a bits + γ (.inl .kappa) * eqFinalAt a * variantColumnSum a := by
  simp only [summand, map_sum, map_mul, MvPolynomial.eval_C, eval_onePartProd,
    List.map_cons, List.map_nil, List.prod_cons, List.prod_nil, mul_one,
    term_split x γ a bits, Finset.sum_add_distrib, Finset.sum_ite_eq', Finset.mem_univ, ite_true,
    trueAddressClaim, fold, Finset.sum_mul, ite_mul, zero_mul]
  exact congrArg (· + _) Finset.sum_comm

/-- One false input claim makes the claim after the draw true with probability at most
`1 / |F|`: the gap `∑_t γ_t (c_t − trueValue t)` is affine in `γ`, and `γ = 1_t` shows it is not
identically zero. -/
theorem draw_bound (x : ZicclsmBytecodeInput adm) (bits : adm.layout.BitTable)
    (bad : ¬ InputHolds x bits) :
    Pr{let γ ← $ᵗ (ZicclsmBytecodeTerm adm → F128)}[SumHolds x γ bits] ≤
      (Fintype.card F128 : ℝ≥0∞)⁻¹ := by
  let gap := fun γ : ZicclsmBytecodeTerm adm → F128 =>
    ∑ t, γ t * (claimed x t - trueValue x bits t)
  have single (t) : gap (Pi.single t 1) = claimed x t - trueValue x bits t := by
    simp only [gap, Pi.single_apply, ite_mul, one_mul, zero_mul, Finset.sum_ite_eq',
      Finset.mem_univ, ite_true]
  refine (prEvent_mono _ _ _ fun γ (h : SumHolds x γ bits) => (?_ : gap γ = 0)).trans
    (prob_affine_zero gap (fun u v s => ?_) fun zero => bad fun t => ?_)
  · rw [SumHolds, cubeSum_summand, inputClaim] at h
    simp only [gap, mul_sub, Finset.sum_sub_distrib, h, sub_self]
  · simp only [gap, Pi.add_apply, Pi.smul_apply, Pi.zero_apply, smul_eq_mul, zero_mul,
      Finset.sum_const_zero, sub_zero, add_mul, Finset.sum_add_distrib, Finset.mul_sum, mul_assoc]
  · exact sub_eq_zero.mp ((single t).symm.trans (zero _))

end ZicclsmBytecode

open ZicclsmBytecode (cubeSum_summand draw_bound)

variable (adm) {O : OracleBundle} (bitsOf : O.Data → adm.layout.BitTable) {PortIn : Type}

/-- **The member of the mask-2 address batch satisfies `MemberFacts`.** It does not defer, and
true output claims say that `z_bc` is the true address claim. Its polynomial has degree at most
two in each variable, its sum over the rows is the claim after the draw, and at the batch point
it is its term at the true address claim. -/
theorem zicclsmBytecodeBatch_memberFacts {Out : Type} (mk : ZicclsmBytecodeOutput adm → Out)
    (fst : Out → ZicclsmBytecodeOutput adm) (fst_mk : ∀ y, fst (mk y) = y) :
    (zicclsmBytecodeBatch adm bitsOf (PortIn := PortIn) mk fst).MemberFacts :=
  .ofHonest _ rfl (fun _ _ => ⟨fun h _ => h, fun h => h ()⟩)
    (fun _ _ _ _ _ _ => by
      simp only [zicclsmBytecodeBatch, fst_mk, ZicclsmBytecode.Post, iff_self])
    (fun _ _ _ k => (MvPolynomial.degreeOf_sum_le k _ _).trans (Finset.sup_le fun _ _ =>
      (MvPolynomial.degreeOf_C_mul_le _ _ _).trans (degreeOf_onePartProd_le _ k)))
    (fun x d r _ => (ZicclsmBytecode.term_honest x.claims.1 x.value r (bitsOf d)).symm)

/-- **The draw of `γ` is certified** with error `1 / |F|`: true input claims give the claim after
the draw at every draw (`cubeSum_summand`), and from false input claims the draw makes it true
with probability at most `1 / |F|` (`draw_bound`). The mirror claim and the port claims do not
depend on the draw. -/
theorem zicclsmBytecodeDraw_cert (PortPre : PortIn → O.Data → Prop) :
    (zicclsmBytecodeDraw adm bitsOf PortPre).Cert := by
  refine drawStage_cert (fun x d γ ⟨⟨h, mirror⟩, port⟩ => ⟨port, ?_, mirror⟩) fun x d bad => ?_
  · rw [ZicclsmBytecode.SumHolds, cubeSum_summand]
    exact Finset.sum_congr rfl fun t _ => congrArg (γ t * ·) (h t)
  refine prob_le_of_not_imp (A := ZicclsmBytecode.InputHolds x.1 (bitsOf d))
    (B := BytecodeMirrorRestricted adm.layout x.1.r₃ (bitsOf d) ∧ PortPre x.2 d)
    (fun h => bad ⟨⟨h.1, h.2.1⟩, h.2.2⟩) (fun _ h => ⟨h.2.2, h.1⟩) fun h => ?_
  exact (prEvent_mono _ _ _ fun _ h => h.2.1).trans (draw_bound x.1 (bitsOf d) h)

/-- **The mask-2 halt check is certified** with error zero: on a true `FinalRowHalts` the check
succeeds (`zicclsmHaltCheck_iff`) and the stage forwards the other input claims unchanged, and a
successful check gives `FinalRowHalts`. -/
theorem zicclsmHaltCheckStage_cert (PortPre : PortIn → O.Data → Prop) :
    (zicclsmHaltCheckStage adm bitsOf PortPre).Cert :=
  checkStage_cert (fun _ _ ⟨rest, halts⟩ => ⟨(zicclsmHaltCheck_iff adm).2 halts, rest⟩)
    fun _ _ pass rest => ⟨rest, (zicclsmHaltCheck_iff adm).1 pass⟩

/-- **The plain stage is certified**: the halt check, the draw of `γ`, then the batch with its
mirror side, from the input claims, the mirror claim and the claimed halt to the true address
claim and the vanishing bytecode mirror residuals at `a_bc`. -/
theorem memoryBytecodeZicclsmPlainStage_cert (Field : OccupiedSlot adm.occupancy → Type) :
    (memoryBytecodeZicclsmPlainStage adm bitsOf (PortIn := PortIn) Field).Cert :=
  Stage.Cert.seq (input := id) (zicclsmHaltCheckStage_cert adm bitsOf _)
    (Stage.Cert.seq (input := id) (zicclsmBytecodeDraw_cert adm bitsOf _)
      ((zicclsmBytecodeBatch adm bitsOf _ Prod.fst).stageWithSide_cert
        (zicclsmBytecodeBatch_memberFacts adm bitsOf _ Prod.fst fun _ => rfl) _) fun y d =>
      (iff_of_eq (true_and _)).trans (and_congr Iff.rfl
        (bytecodeMirrorPoly_eq_zero_iff adm.layout y.claims.1.r₃ (bitsOf d)).symm))
    fun _ _ => Iff.rfl

variable {counts : DrawCounts} (G : Geometry adm.occupancy counts)
  (pubOf : PortIn → (s : OccupiedSlot adm.occupancy) →
    Publics (adm.occupancy.dim s.1) (counts.cycle s.1) (counts.base s.1))
  (table : (s : OccupiedSlot adm.occupancy) → G.Field s → O.Data →
    Fin (2 ^ adm.occupancy.dim s.1) → F128)

/-- **The port draw beside the address claims is certified** at the error of the port draw: the
draw passes the address claims on (`drawStage_keeps`). -/
theorem zicclsmPortsDraw_cert : (zicclsmPortsDraw adm bitsOf G pubOf table).Cert :=
  Stage.Cert.besideKept (portsDrawStage_cert _) (drawStage_keeps id) _

/-- **The hosted stage is certified**: the halt check, the draw of `γ`, the port draw, then the
address batch with the port members and the mirror side, from the input claims, the mirror
claim, the port claims and the claimed halt to the true address claim, the endpoint claims and
the vanishing bytecode mirror residuals at `a_bc`. -/
theorem memoryBytecodeZicclsmHostedStage_cert :
    (memoryBytecodeZicclsmHostedStage adm bitsOf G pubOf table).Cert := by
  have batch : ((zicclsmHostedBatch adm bitsOf G pubOf table).stageWithSide
      (hostExtendSide (zicclsmBytecodeMirror adm bitsOf id id fun _ => rfl))).Cert :=
    hostExtend_stageWithSide_cert
      (zicclsmBytecodeBatch_memberFacts adm bitsOf (PortIn := PortIn) id id fun _ => rfl)
      (straddlePortGroup_memberFacts _) (.inl rfl) _
  have tail : ((zicclsmPortsDraw adm bitsOf G pubOf table).seq
      ((zicclsmHostedBatch adm bitsOf G pubOf table).stageWithSide
        (hostExtendSide (zicclsmBytecodeMirror adm bitsOf id id fun _ => rfl)))
      fun w => (w.claims, w)).Cert := by
    refine Stage.Cert.seq (zicclsmPortsDraw_cert adm bitsOf G pubOf table) batch fun y d => ?_
    have side : (∀ c, (hostExtendSide
        (G := straddlePortGroup (zicclsmPortModel adm G pubOf table))
        (zicclsmBytecodeMirror adm bitsOf id id fun _ => rfl)).poly (y.claims, y) d c = 0) ↔
        BytecodeMirrorRestricted adm.layout y.claims.claims.1.r₃ (bitsOf d) :=
      (forall_congr' fun _ => (MvPolynomial.rename_injective _
        (MemberWindow.last _ _).injective).eq_iff' (map_zero _)).trans
        (bytecodeMirrorPoly_eq_zero_iff adm.layout _ _)
    exact ⟨fun ⟨members, sum, mirror⟩ => ⟨⟨sum, members⟩, side.2 mirror⟩,
      fun ⟨⟨sum, members⟩, mirror⟩ => ⟨members, sum, side.1 mirror⟩⟩
  exact Stage.Cert.seq (zicclsmHaltCheckStage_cert adm bitsOf _)
    (Stage.Cert.seq (zicclsmBytecodeDraw_cert adm bitsOf _) tail fun _ _ => Iff.rfl)
    fun _ _ => Iff.rfl

/-- **`memory.bytecode` for `RV64I_Zicclsm` is certified**: with no straddle family it is the
plain stage, and with one the hosted stage. From true input claims, the claimed halt and, with a
family, the port claims included, every honest run accepts with true output claims; from false
input claims an accepting run ends with true output claims only through a bad draw of `γ`, a bad
port draw or a bad challenge of the batch. -/
theorem memoryBytecodeZicclsmStage_cert :
    (memoryBytecodeZicclsmStage adm bitsOf G pubOf table).Cert := by
  unfold memoryBytecodeZicclsmStage
  split
  · exact memoryBytecodeZicclsmHostedStage_cert adm bitsOf G pubOf table
  · exact memoryBytecodeZicclsmPlainStage_cert adm bitsOf G.Field

/-! ## The errors -/

/-- **The error of the plain stage** is `(2b + 2) / |F|`: zero for the halt check, `1 / |F|` for
the draw of `γ` and `(2b + 1) / |F|` for the batch of `b` rounds of degree two. -/
theorem memoryBytecodeZicclsmPlainStage_errBound (Field : OccupiedSlot adm.occupancy → Type) :
    (memoryBytecodeZicclsmPlainStage adm bitsOf (PortIn := PortIn) Field).errBound =
      (2 * adm.layout.logKBytecode + 2 : ℝ≥0∞) / Fintype.card F128 := by
  have q : (Fintype.card F128 : NNReal) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
  have degree (j) : (zicclsmBytecodeBatch adm bitsOf (PortIn := PortIn)
      (fun y => (y, ZicclsmBytecode.noEndpoints (Field := Field))) Prod.fst).degree j = 2 := rfl
  have rounds : (zicclsmBytecodeBatch adm bitsOf (PortIn := PortIn)
      (fun y => (y, ZicclsmBytecode.noEndpoints (Field := Field))) Prod.fst).rounds =
      adm.layout.logKBytecode := rfl
  simp only [memoryBytecodeZicclsmPlainStage, zicclsmHaltCheckStage, checkStage,
    zicclsmBytecodeDraw, Stage.seq, zero_add, drawStage, Batch.stageWithSide, BatchSpec.errBound,
    degree, Finset.sum_const, Finset.card_univ, Fintype.card_fin, rounds, nsmul_eq_mul,
    Nat.cast_ofNat, ENNReal.coe_div q]
  push_cast [div_eq_mul_inv]
  ring

/-- **With no family the error is that of the RV64I stage** at the same bytecode size. -/
theorem memoryBytecodeZicclsmPlainStage_errBound_eq (Field : OccupiedSlot adm.occupancy → Type)
    (admitted : Verifier.Admitted) (bitsOf₀ : O.Data → BitTable admitted)
    (h : admitted.logKBytecode = adm.layout.logKBytecode) :
    (memoryBytecodeZicclsmPlainStage adm bitsOf (PortIn := PortIn) Field).errBound =
      (memoryBytecodeStage admitted bitsOf₀).errBound := by
  rw [memoryBytecodeZicclsmPlainStage_errBound, memoryBytecodeStage_errBound, h]

/-- **The error of the hosted stage** is at most `(M + 3 + 2 max(b, M + 1) + M (d + e)) / |F|`
when the port model has degree bounds `d` and `e` (`StraddlePortModel.DegreeBounds`): zero for
the halt check, `1 / |F|` for the draw of `γ`, `(M + 1) / |F|` for the port draw and at most
`(1 + 2 max(b, M + 1) + M (d + e)) / |F|` for the batch with the port members. -/
theorem memoryBytecodeZicclsmHostedStage_errBound_le {d e : ℕ}
    (DegreeBounds : (zicclsmPortModel adm G pubOf table).DegreeBounds d e) :
    (memoryBytecodeZicclsmHostedStage adm bitsOf G pubOf table).errBound ≤
      ((adm.occupancy.M + 3 + 2 * max adm.layout.logKBytecode (adm.occupancy.M + 1) +
        adm.occupancy.M * (d + e) : ℕ) : ℝ≥0∞) / Fintype.card F128 := by
  have batch := hostExtend_straddlePortGroup_errBound_le (zicclsmPortModel adm G pubOf table)
    (zicclsmBytecodeBatch adm bitsOf (PortIn := PortIn) id id) (fun _ => le_rfl) DegreeBounds
  rw [show (zicclsmBytecodeBatch adm bitsOf (PortIn := PortIn) id id).rounds =
    adm.layout.logKBytecode from rfl] at batch
  change 0 + ((Fintype.card F128 : ℝ≥0∞)⁻¹ + (((adm.occupancy.M + 1 : ℕ) : ℝ≥0∞) /
    Fintype.card F128 + (zicclsmHostedBatch adm bitsOf G pubOf table).errBound)) ≤ _
  refine (add_le_add le_rfl (add_le_add le_rfl (add_le_add le_rfl batch))).trans (le_of_eq ?_)
  simp only [div_eq_mul_inv]
  push_cast
  ring

end BinaryJoltQed.Piop.Stages
