import BinaryJoltQed.Piop.Stages.Memory.Bytecode.CommittedCert
import BinaryJoltQed.Piop.Stages.Ports.Degrees
import BinaryJoltQed.Piop.Stages.Zicclsm.BytecodeCert
import BinaryJoltQed.Piop.Stages.Zicclsm.Committed.ColumnFolds

/-!
# Certificate of committed `memory.bytecode` for `RV64I_Zicclsm`

The committed mask-2 stage is certified on the honest key (`StaticEncodesZicclsm`), with the
errors of the committed RV64I stage when no straddle family is declared and those of the port
draw and the port members on top when one is (`memoryBytecodeZicclsmCommittedStage_cert`).

* **The draw of `γ`** charges `1 / |F|`: the claim after the draw is affine in `γ`.
* **The port draw** charges `(M + 1) / |F|` (`portsDrawStage_cert`) and keeps the address claims
  beside it.
* **The address batch** charges `(1 + ∑_j deg_j) / |F|`: `2 b + 1` alone, and at most
  `1 + 2 max(b, M + 1) + M (d + e)` with the port members, for families of at most `d` cycle
  chunks and `e` base chunks (`Geometry.degreeBounds`). Its output claim fixes both sent values,
  `z_bc` and the 256 columns.
* **The draw of `ρ_col`** charges `1 / |F|`: false columns give a true face claim with
  probability at most `1 / |F|`, and with true columns the folds from the columns are the true
  folds (`foldsFromColumnsZicclsm_eq_fold`), so a false `z_bc` is not the address claim with them.

## Main statements

* `memoryBytecodeZicclsmCommittedStage_cert`: the stage is certified on the honest key.
* `memoryBytecodeZicclsmCommittedPlainStage_errBound`: with no family the error is
  `(2b + 3) / |F|`, the error of the committed RV64I stage
  (`memoryBytecodeZicclsmCommittedPlainStage_errBound_eq`).
* `memoryBytecodeZicclsmCommittedHostedStage_errBound_le`: with a family the error is at most
  `(M + 4 + 2 max(b, M + 1) + M (d + e)) / |F|`.

## References

* `crates/binary-jolt-verifier/src/verifier/memory/stream.rs:106-242`: the order of the draw of
  `γ`, the port draw and the fused batch.
* `crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::verify` (lines 1107-1128):
  the batch, then the draw of `ρ_col` at line 1117.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive Interaction OracleComp
open MvPolynomial (C eval)
open BinaryJoltQed.Protocol
open BinaryJoltQed.Protocol.EvalContext (mleAt)
open BinaryJoltQed.Protocol.Tables (BytecodeGroup ofBool)
open BinaryJoltQed.Verifier.Transcript (F128)
open StraddlePort
open scoped ENNReal

variable {adm : ZicclsmAdmitted}

namespace ZicclsmCommittedBytecode

open ZicclsmBytecode (group row readTable claimed)

/-- **The polynomial of the batch sums over the rows to the combined true values**. -/
theorem cubeSum_summand (x : ZicclsmBytecodeInput adm) (γ : ZicclsmBytecodeTerm adm → F128)
    (bits : adm.layout.BitTable) (tbl : StaticTable adm.committedMeta.shape) :
    Hosted.cubeSum (summand x γ bits tbl) = ∑ t, γ t * trueValue x bits tbl t := by
  simp only [summand, Hosted.cubeSum, map_sum, map_mul, MvPolynomial.eval_C]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun t _ => ?_
  rw [← Finset.mul_sum]
  have h := cubeSum_onePartProd [row x t, table x bits tbl t]
  simp only [Hosted.cubeSum, List.map_cons, List.map_nil, List.prod_cons, List.prod_nil,
    mul_one] at h
  rw [h, trueValue]

/-- Only the membership term has no cycle-weight group. -/
private theorem group_eq_none {t : ZicclsmBytecodeTerm adm} :
    group t = none ↔ t = .inl .kappa := by
  rcases t with t | t
  · cases t <;> simp only [ZicclsmBytecode.group_inl, BytecodeTerm.group, reduceCtorEq,
      Sum.inl.injEq, iff_self]
  · simp only [ZicclsmBytecode.group_inr, reduceCtorEq]

/-- The extension of `eq(f, ·)` at `a` is `eq(f, a)`, with `f` the final row of the metadata. -/
private theorem mleAt_eqFinal (a : Fin adm.layout.logKBytecode → F128) :
    mleAt a (fun k => ZicclsmBytecode.eqFinalAt (adm := adm) (bits k)) =
      eqFinalMeta adm.committedMeta a := by
  rw [← adm.eqFinalAt_committedMeta]
  unfold ZicclsmBytecode.eqFinalAt BytecodeView.eqFinal
  split
  · exact mleAt_eq a _
  · exact mleAt_const a 0

/-- **The halt table at `a` is the halt term of the face's columns at `a`**: the halt term is
linear in the columns. -/
theorem mleAt_haltRow (tbl : StaticTable adm.committedMeta.shape)
    (a : Fin adm.layout.logKBytecode → F128) :
    mleAt a (haltRow tbl) =
      committedHaltTerm adm.committedMeta.panic (staticFaceColumns tbl .bytecode a) := by
  unfold haltRow committedHaltTerm
  simp only [mleAt_add, mleAt_sum, mleAt_mul_const]
  rfl

/-- **Term `t` at the address point, split by group**, with the halt table for `κ`. -/
private theorem term_split (x : ZicclsmBytecodeInput adm) (γ : ZicclsmBytecodeTerm adm → F128)
    (a : Fin adm.layout.logKBytecode → F128) (bits : adm.layout.BitTable)
    (tbl : StaticTable adm.committedMeta.shape) (t : ZicclsmBytecodeTerm adm) :
    γ t * (mleAt a (row x t) * mleAt a (table x bits tbl t)) =
      (∑ e, if group t = some e then
          γ t * mleAt a (row x t) * mleAt a (readTable x bits e) else 0) +
      if t = .inl .kappa then γ (.inl .kappa) * eqFinalMeta adm.committedMeta a *
        committedHaltTerm adm.committedMeta.panic (staticFaceColumns tbl .bytecode a)
      else 0 := by
  cases h : group t with
  | some e =>
    have ne : t ≠ .inl .kappa := fun eq => by rw [eq] at h; exact nomatch h
    simp only [table, h, Option.some.injEq, Finset.sum_ite_eq, Finset.mem_univ, ite_true,
      ne, ite_false, add_zero, mul_assoc]
  | none =>
    obtain rfl := group_eq_none.mp h
    simp only [h, reduceCtorEq, ite_false, Finset.sum_const_zero, ite_true, zero_add, table,
      ZicclsmBytecode.row_inl, ZicclsmBytecode.nativeRow_kappa, mleAt_eqFinal, mleAt_haltRow,
      mul_assoc]

/-- The honest sent values give the member its value at the batch point as its term. -/
theorem term_honest (x : ZicclsmBytecodeInput adm) (γ : ZicclsmBytecodeTerm adm → F128)
    (a : Fin adm.layout.logKBytecode → F128) (bits : adm.layout.BitTable)
    (tbl : StaticTable adm.committedMeta.shape) :
    eval a (summand x γ bits tbl) =
      ZicclsmBytecode.trueAddressClaim x γ a bits + γ (.inl .kappa) *
        eqFinalMeta adm.committedMeta a *
        committedHaltTerm adm.committedMeta.panic (staticFaceColumns tbl .bytecode a) := by
  simp only [summand, map_sum, map_mul, MvPolynomial.eval_C, eval_onePartProd,
    List.map_cons, List.map_nil, List.prod_cons, List.prod_nil, mul_one,
    term_split x γ a bits tbl, Finset.sum_add_distrib, Finset.sum_ite_eq', Finset.mem_univ,
    ite_true, ZicclsmBytecode.trueAddressClaim_eq_sum, ZicclsmBytecode.fold_eq_sum,
    Finset.sum_mul, ite_mul, zero_mul]
  exact congrArg (· + _) Finset.sum_comm

/-- The combined input claim, written as its sum over the terms. -/
private theorem inputClaim_eq_sum (x : ZicclsmBytecodeInput adm)
    (γ : ZicclsmBytecodeTerm adm → F128) :
    ZicclsmBytecode.inputClaim x γ = ∑ t, γ t * claimed x t :=
  rfl

/-- One false input claim makes the claim after the draw true with probability at most
`1 / |F|`: the gap `∑_t γ_t (c_t − trueValue t)` is affine in `γ`, and `γ = 1_t` shows it is not
identically zero. -/
theorem draw_bound (x : ZicclsmBytecodeInput adm) (bits : adm.layout.BitTable)
    (tbl : StaticTable adm.committedMeta.shape) (bad : ¬ InputHolds x bits tbl) :
    Pr{let γ ← $ᵗ (ZicclsmBytecodeTerm adm → F128)}[SumHolds x γ bits tbl] ≤
      (Fintype.card F128 : ℝ≥0∞)⁻¹ := by
  let gap := fun γ : ZicclsmBytecodeTerm adm → F128 =>
    ∑ t, γ t * (claimed x t - trueValue x bits tbl t)
  have single (t) : gap (Pi.single t 1) = claimed x t - trueValue x bits tbl t := by
    simp only [gap, Pi.single_apply, ite_mul, one_mul, zero_mul, Finset.sum_ite_eq',
      Finset.mem_univ, ite_true]
  refine (prEvent_mono _ _ _ fun γ (h : SumHolds x γ bits tbl) => (?_ : gap γ = 0)).trans
    (prob_affine_zero gap (fun u v s => ?_) fun zero => bad fun t => ?_)
  · rw [SumHolds, cubeSum_summand, inputClaim_eq_sum] at h
    simp only [gap, mul_sub, Finset.sum_sub_distrib, h, sub_self]
  · simp only [gap, Pi.add_apply, Pi.smul_apply, Pi.zero_apply, smul_eq_mul, zero_mul,
      Finset.sum_const_zero, sub_zero, add_mul, Finset.sum_add_distrib, Finset.mul_sum, mul_assoc]
  · exact sub_eq_zero.mp ((single t).symm.trans (zero _))

end ZicclsmCommittedBytecode

open ZicclsmCommittedBytecode (cubeSum_summand draw_bound)

variable (adm) {O : OracleBundle} (bitsOf : O.Data → adm.layout.BitTable)
  (staticOf : O.Data → StaticTable adm.committedMeta.shape) {PortIn : Type}

/-- **The member of the committed mask-2 batch satisfies `MemberFacts`.** Its output claim fixes
both sent values, `z_bc` and the columns, so a compensating pair `(z_bc', c')` fails it. -/
theorem zicclsmCommittedBatch_memberFacts {Out : Type} (mk : ZicclsmCommittedBatchOut adm → Out)
    (fst : Out → ZicclsmCommittedBatchOut adm) (fst_mk : ∀ y, fst (mk y) = y) :
    (zicclsmCommittedBatch adm bitsOf staticOf (PortIn := PortIn) mk fst).MemberFacts :=
  .ofHonest _ rfl (fun _ _ => ⟨fun h _ => h, fun h => h ()⟩)
    (fun _ _ _ _ _ _ => by
      simp only [zicclsmCommittedBatch, fst_mk, ZicclsmCommittedBytecode.BatchPost]
      exact Prod.ext_iff)
    (fun _ _ _ k => (MvPolynomial.degreeOf_sum_le k _ _).trans (Finset.sup_le fun _ _ =>
      (MvPolynomial.degreeOf_C_mul_le _ _ _).trans (degreeOf_onePartProd_le _ k)))
    (fun x d r _ =>
      (ZicclsmCommittedBytecode.term_honest x.claims.1 x.value r (bitsOf d) (staticOf d)).symm)

/-- **The draw of `γ` is certified** with error `1 / |F|`; the mirror claim and the port claims
do not depend on the draw. -/
theorem zicclsmCommittedDraw_cert (PortPre : PortIn → O.Data → Prop) :
    (zicclsmCommittedDraw adm bitsOf staticOf PortPre).Cert := by
  refine drawStage_cert (fun x d γ ⟨⟨h, mirror⟩, port⟩ => ⟨port, ?_, mirror⟩) fun x d bad => ?_
  · rw [ZicclsmCommittedBytecode.SumHolds, cubeSum_summand,
      ZicclsmCommittedBytecode.inputClaim_eq_sum]
    exact Finset.sum_congr rfl fun t _ => congrArg (γ t * ·) (h t)
  refine prob_le_of_not_imp
    (A := ZicclsmCommittedBytecode.InputHolds x.1 (bitsOf d) (staticOf d))
    (B := BytecodeMirrorRestricted adm.layout x.1.r₃ (bitsOf d) ∧ PortPre x.2 d)
    (fun h => bad ⟨⟨h.1, h.2.1⟩, h.2.2⟩) (fun _ h => ⟨h.2.2, h.1⟩) fun h => ?_
  exact (prEvent_mono _ _ _ fun _ h => h.2.1).trans (draw_bound x.1 (bitsOf d) (staticOf d) h)

/-! ## The draw of `ρ_col` -/

/-- **The face claim of `ρ_col` holds** exactly when the halving at `ρ_7` of the sent columns is
that of the face's true columns. -/
private theorem holds_faceClaim (y : ZicclsmCommittedBatchOut adm) (d : O.Data)
    (ρ : Fin 8 → F128) :
    (zicclsmColumnOutput adm y ρ).opening.Holds staticOf d ↔ ∀ i,
      halve (n := 7) (ρ 7) y.columns i =
        halve (n := 7) (ρ 7) (staticFaceColumns (staticOf d) .bytecode y.aBc) i := by
  simp only [zicclsmColumnOutput, StaticFaceClaim.Holds, staticFaceClaimOf,
    columnPartials_eq_halve]
  rfl

variable {staticOf}

/-- **With the true columns the output folds are the true folds**, so the address claim with
them is the true address claim. -/
theorem addressClaimWithFolds_zicclsmTrueColumns (encodes : StaticEncodesZicclsm adm staticOf)
    (x : ZicclsmBytecodeInput adm) (γ : ZicclsmBytecodeTerm adm → F128)
    (a : Fin adm.layout.logKBytecode → F128) (d : O.Data) :
    ZicclsmCommittedBytecode.addressClaimWithFolds x a
        (foldsFromColumnsZicclsm x γ a (staticFaceColumns (staticOf d) .bytecode a)) (bitsOf d) =
      ZicclsmBytecode.trueAddressClaim x γ a (bitsOf d) := by
  simp only [ZicclsmCommittedBytecode.addressClaimWithFolds,
    foldsFromColumnsZicclsm_eq_fold encodes]
  rfl

/-- **The draw of `ρ_col` is certified** on the honest key, with error `1 / |F|`, beside the
endpoint claims `EPost`. From true batch claims the output claims hold at every `ρ_col`. From
false ones: a false mirror claim or endpoint claim is never made true; false columns give a true
face claim with probability at most `1 / |F|`; with true columns a false `z_bc` is not the address
claim with the true folds. -/
theorem zicclsmStaticColDrawStage_cert (encodes : StaticEncodesZicclsm adm staticOf)
    {E : Type} (EPost : E → O.Data → Prop) :
    (zicclsmStaticColDrawStage adm bitsOf staticOf EPost).Cert := by
  refine drawMapStage_cert (fun y d ρ ⟨⟨⟨hz, hc⟩, he⟩, mirror⟩ => ⟨⟨?_, ?_, mirror⟩, he⟩)
    fun y d bad => ?_
  · change y.1.zBc = ZicclsmCommittedBytecode.addressClaimWithFolds y.1.input y.1.aBc
      (foldsFromColumnsZicclsm _ _ _ _) _
    rw [hc, addressClaimWithFolds_zicclsmTrueColumns adm bitsOf encodes]
    exact hz
  · exact (holds_faceClaim adm staticOf y.1 d ρ).mpr fun i => by rw [hc]
  refine prob_le_of_not_imp
    (A := ZicclsmCommittedBytecode.BatchPost y.1 (bitsOf d) (staticOf d))
    (B := EPost y.2 d ∧ BytecodeMirrorPending adm.layout y.1.input.r₃ y.1.aBc (bitsOf d))
    (fun h => bad ⟨⟨h.1, h.2.1⟩, h.2.2⟩) (fun _ h => ⟨h.2, h.1.2.2⟩) fun npost => ?_
  by_cases hc : y.1.columns = staticFaceColumns (staticOf d) .bytecode y.1.aBc
  · refine (prEvent_eq_zero_of_forall_not _ _ fun ρ h => npost ⟨?_, hc⟩).trans_le bot_le
    have hz : y.1.zBc = ZicclsmCommittedBytecode.addressClaimWithFolds y.1.input y.1.aBc
        (foldsFromColumnsZicclsm _ _ _ _) _ := h.1.1
    rwa [hc, addressClaimWithFolds_zicclsmTrueColumns adm bitsOf encodes] at hz
  · have key := prob_halve_eq_le (V := Fin 8 → F128) (n := 7) (fun v => v 7)
      (fun a b t => by simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul])
      (fun v => ⟨fun _ => v, rfl⟩) hc
    exact (prEvent_mono _ _ _ fun ρ h =>
      (holds_faceClaim adm staticOf y.1 d ρ).mp h.1.2.1).trans key

/-! ## The stage -/

/-- **The plain stage is certified** on the honest key: the draw of `γ`, the committed batch with
its mirror side, then the draw of `ρ_col`. -/
theorem memoryBytecodeZicclsmCommittedPlainStage_cert
    (encodes : StaticEncodesZicclsm adm staticOf) {counts : DrawCounts} (K : Type) [Inhabited K]
    (Field : OccupiedSlot adm.occupancy → Type) :
    (memoryBytecodeZicclsmCommittedPlainStage adm bitsOf staticOf (PortIn := PortIn)
      (counts := counts) K Field).Cert :=
  Stage.Cert.seq (input := id) (zicclsmCommittedDraw_cert adm bitsOf staticOf _)
    (Stage.Cert.seq (input := id)
      ((zicclsmCommittedBatch adm bitsOf staticOf _ Prod.fst).stageWithSide_cert
        (zicclsmCommittedBatch_memberFacts adm bitsOf staticOf _ Prod.fst fun _ => rfl) _)
      (zicclsmStaticColDrawStage_cert adm bitsOf encodes _)
      fun _ _ => (and_congr_left' (iff_of_eq (and_true _))).symm)
    fun y d => (iff_of_eq (true_and _)).trans (and_congr Iff.rfl
      (bytecodeMirrorPoly_eq_zero_iff adm.layout y.claims.1.r₃ (bitsOf d)).symm)

variable {counts : DrawCounts} (G : Geometry adm.occupancy counts)
  {K : Type} (keyOf : PortIn → K)
  (pubOf : PortIn → (s : OccupiedSlot adm.occupancy) →
    Publics (adm.occupancy.dim s.1) (counts.cycle s.1) (counts.base s.1))
  (E : Grouping G) (table : G.LaneTables O K) (hT : table.Aliased E)

/-- **The port draw beside the committed address claims is certified** at the error of the port
draw: the draw passes the address claims on (`drawStage_keeps`). -/
theorem zicclsmCommittedPortsDraw_cert :
    (zicclsmCommittedPortsDraw adm bitsOf staticOf G keyOf pubOf E table hT).Cert :=
  Stage.Cert.besideKept (portsDrawStage_cert _) (drawStage_keeps id) _

/-- **The hosted stage is certified** on the honest key: the draw of `γ`, the port draw, the
committed batch with the port members and the mirror side, then the draw of `ρ_col` beside the
endpoint claims. -/
theorem memoryBytecodeZicclsmCommittedHostedStage_cert
    (encodes : StaticEncodesZicclsm adm staticOf) :
    (memoryBytecodeZicclsmCommittedHostedStage adm bitsOf staticOf G keyOf pubOf E table
      hT).Cert := by
  have batch : ((zicclsmCommittedHostedBatch adm bitsOf staticOf G keyOf pubOf E table
      hT).stageWithSide
      (hostExtendSide (zicclsmCommittedMirror adm bitsOf staticOf id id fun _ => rfl))).Cert :=
    hostExtend_stageWithSide_cert
      (zicclsmCommittedBatch_memberFacts adm bitsOf staticOf (PortIn := PortIn) id id
        fun _ => rfl)
      (straddlePortGroup_memberFacts _) (.inl rfl) _
  have tail : ((zicclsmCommittedPortsDraw adm bitsOf staticOf G keyOf pubOf E table hT).seq
      (((zicclsmCommittedHostedBatch adm bitsOf staticOf G keyOf pubOf E table hT).stageWithSide
          (hostExtendSide (zicclsmCommittedMirror adm bitsOf staticOf id id fun _ => rfl))).seq
        (zicclsmStaticColDrawStage adm bitsOf staticOf
          (straddlePortGroup (zicclsmPortModel adm G keyOf pubOf E table hT)).Post) id)
      fun w => (w.claims, w)).Cert := by
    refine Stage.Cert.seq (zicclsmCommittedPortsDraw_cert adm bitsOf G keyOf pubOf E table hT)
      (Stage.Cert.seq batch (zicclsmStaticColDrawStage_cert adm bitsOf encodes _)
        fun _ _ => Iff.rfl) fun y d => ?_
    have side : (∀ c, (hostExtendSide
        (G := straddlePortGroup (zicclsmPortModel adm G keyOf pubOf E table hT))
        (zicclsmCommittedMirror adm bitsOf staticOf id id fun _ => rfl)).poly
          (y.claims, y) d c = 0) ↔
        BytecodeMirrorRestricted adm.layout y.claims.claims.1.r₃ (bitsOf d) :=
      (forall_congr' fun _ => (MvPolynomial.rename_injective _
        (MemberWindow.last _ _).injective).eq_iff' (map_zero _)).trans
        (bytecodeMirrorPoly_eq_zero_iff adm.layout _ _)
    exact ⟨fun ⟨members, sum, mirror⟩ => ⟨⟨sum, members⟩, side.2 mirror⟩,
      fun ⟨⟨sum, members⟩, mirror⟩ => ⟨members, sum, side.1 mirror⟩⟩
  exact Stage.Cert.seq (zicclsmCommittedDraw_cert adm bitsOf staticOf _) tail fun y d =>
    and_congr (portGapsVanish_iff (adm := adm) (G := G) (keyOf := keyOf) (pubOf := pubOf)
      (table := table) ..) Iff.rfl

/-- **Committed `memory.bytecode` for `RV64I_Zicclsm` is certified** on the honest key: with no
straddle family it is the plain stage, and with one the hosted stage. From false input claims an
accepting run ends with true output claims only through a bad draw of `γ`, a bad port draw, a bad
challenge of the batch or a bad `ρ_col`. -/
theorem memoryBytecodeZicclsmCommittedStage_cert [Inhabited K]
    (encodes : StaticEncodesZicclsm adm staticOf) :
    (memoryBytecodeZicclsmCommittedStage adm bitsOf staticOf G keyOf pubOf E table hT).Cert := by
  unfold memoryBytecodeZicclsmCommittedStage
  split
  · exact memoryBytecodeZicclsmCommittedHostedStage_cert adm bitsOf G keyOf pubOf E table hT encodes
  · exact memoryBytecodeZicclsmCommittedPlainStage_cert adm bitsOf encodes K E.Sent

/-! ## The errors -/

variable (staticOf)

/-- **The error of the plain stage** is `(2b + 3) / |F|`: `1 / |F|` for the draw of `γ`,
`(2b + 1) / |F|` for the batch of `b` rounds of degree two and `1 / |F|` for the draw of
`ρ_col`. -/
theorem memoryBytecodeZicclsmCommittedPlainStage_errBound {counts : DrawCounts} (K : Type)
    [Inhabited K] (Field : OccupiedSlot adm.occupancy → Type) :
    (memoryBytecodeZicclsmCommittedPlainStage adm bitsOf staticOf (PortIn := PortIn)
      (counts := counts) K Field).errBound =
      (2 * adm.layout.logKBytecode + 3 : ℝ≥0∞) / Fintype.card F128 := by
  have q : (Fintype.card F128 : NNReal) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
  have degree (j) : (zicclsmCommittedBatch adm bitsOf staticOf (PortIn := PortIn)
      (fun y => (y, ZicclsmBytecode.noEndpoints (counts := counts) (K := K) (Field := Field)))
        Prod.fst).degree j =
      2 := rfl
  have rounds : (zicclsmCommittedBatch adm bitsOf staticOf (PortIn := PortIn)
      (fun y => (y, ZicclsmBytecode.noEndpoints (counts := counts) (K := K) (Field := Field)))
        Prod.fst).rounds =
      adm.layout.logKBytecode := rfl
  simp only [memoryBytecodeZicclsmCommittedPlainStage, zicclsmCommittedDraw,
    zicclsmStaticColDrawStage, drawMapStage, Stage.seq, drawStage, Batch.stageWithSide,
    BatchSpec.errBound, degree, Finset.sum_const, Finset.card_univ, Fintype.card_fin, rounds,
    nsmul_eq_mul, Nat.cast_ofNat, ENNReal.coe_div q]
  push_cast [div_eq_mul_inv]
  ring

/-- **With no family the error is that of the committed RV64I stage** at the same bytecode
size. -/
theorem memoryBytecodeZicclsmCommittedPlainStage_errBound_eq {counts : DrawCounts} (K : Type)
    [Inhabited K]
    (Field : OccupiedSlot adm.occupancy → Type) (admitted : Verifier.Admitted)
    (bitsOf₀ : O.Data → BitTable admitted)
    (staticOf₀ : O.Data → StaticTable admitted.committedMeta.shape)
    (h : admitted.logKBytecode = adm.layout.logKBytecode) :
    (memoryBytecodeZicclsmCommittedPlainStage adm bitsOf staticOf (PortIn := PortIn)
      (counts := counts) K Field).errBound =
      (memoryBytecodeCommittedStage admitted bitsOf₀ staticOf₀).errBound := by
  rw [memoryBytecodeZicclsmCommittedPlainStage_errBound, memoryBytecodeCommittedStage_errBound, h]

/-- **The error of the hosted stage** is at most `(M + 4 + 2 max(b, M + 1) + M (d + e)) / |F|`
for families of at most `d` cycle chunks and `e` base chunks: `1 / |F|` for the draw of `γ`,
`(M + 1) / |F|` for the port draw, at most `(1 + 2 max(b, M + 1) + M (d + e)) / |F|` for the
batch with the port members (`hostExtend_straddlePortGroup_errBound_le` under
`Geometry.degreeBounds`) and `1 / |F|` for the draw of `ρ_col`. -/
theorem memoryBytecodeZicclsmCommittedHostedStage_errBound_le {d e : ℕ}
    (hd : ∀ s, (G.shape s).d ≤ d) (he : ∀ s, (G.shape s).rest + 1 ≤ e) :
    (memoryBytecodeZicclsmCommittedHostedStage adm bitsOf staticOf G keyOf pubOf E table
      hT).errBound ≤
      ((adm.occupancy.M + 4 + 2 * max adm.layout.logKBytecode (adm.occupancy.M + 1) +
        adm.occupancy.M * (d + e) : ℕ) : ℝ≥0∞) / Fintype.card F128 := by
  have deg : (zicclsmPortModel adm G keyOf pubOf E table hT).DegreeBounds d e :=
    have h := Geometry.degreeBounds G (fun x : ZicclsmBytecodeState adm PortIn => keyOf x.claims.2)
      (fun x => pubOf x.claims.2) table.affine hd he
    ⟨h.lane, h.record⟩
  have batch :=
    hostExtend_straddlePortGroup_errBound_le (zicclsmPortModel adm G keyOf pubOf E table hT)
    (zicclsmCommittedBatch adm bitsOf staticOf (PortIn := PortIn) id id) (fun _ => le_rfl) deg
  rw [show (zicclsmCommittedBatch adm bitsOf staticOf (PortIn := PortIn) id id).rounds =
    adm.layout.logKBytecode from rfl] at batch
  change (Fintype.card F128 : ℝ≥0∞)⁻¹ + (((adm.occupancy.M + 1 : ℕ) : ℝ≥0∞) /
    Fintype.card F128 + ((zicclsmCommittedHostedBatch adm bitsOf staticOf G keyOf pubOf
      E table hT).errBound + (Fintype.card F128 : ℝ≥0∞)⁻¹)) ≤ _
  refine (add_le_add le_rfl (add_le_add le_rfl (add_le_add batch le_rfl))).trans (le_of_eq ?_)
  simp only [div_eq_mul_inv]
  push_cast
  ring

end BinaryJoltQed.Piop.Stages
