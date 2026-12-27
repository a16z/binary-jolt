import BinaryJoltQed.Piop.Stages.Configured.BytecodeCert
import BinaryJoltQed.Piop.Stages.Keeps
import BinaryJoltQed.Piop.Stages.Ports.StraddleGroupCert
import BinaryJoltQed.Piop.Stages.Zicclsm.Bytecode

/-!
# Certificate of `memory.bytecode` for `RV64I_Zicclsm`

The mask-2 stage is certified (`memoryBytecodeZicclsmStage_cert`), with the errors of the RV64I
stage when no straddle family is declared and those of the port draw and the port members on top
when one is. The halt check, the draw bound and the address batch are those of
`Configured/BytecodeCert.lean` at the mask-2 view.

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
* `eval_memoryBytecodeZicclsmPlain`: with no family, the verifier's checks are the mask-2 halt
  check, the round checks and `v' = β (z_bc + γ_κ eq(f, a_bc) Σ_y col_y(a_bc))`.

## References

* `crates/binary-jolt-verifier/src/verifier/memory/stream.rs:106-240`: the order of the halt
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
    Hosted.cubeSum (summand x γ bits) = ∑ t, γ t * trueValue x bits t :=
  adm.view.cubeSum_summand straddleRow x.points γ bits

/-- One false input claim makes the claim after the draw true with probability at most
`1 / |F|`: the gap `∑_t γ_t (c_t − trueValue t)` is affine in `γ`, and `γ = 1_t` shows it is not
identically zero. -/
theorem draw_bound (x : ZicclsmBytecodeInput adm) (bits : adm.layout.BitTable)
    (bad : ¬ InputHolds x bits) :
    Pr{let γ ← $ᵗ (ZicclsmBytecodeTerm adm → F128)}[SumHolds x γ bits] ≤
      (Fintype.card F128 : ℝ≥0∞)⁻¹ :=
  adm.view.draw_bound straddleRow x.toView bits bad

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
  adm.view.batch_memberFacts ZicclsmBytecode.straddleRow ZicclsmBytecodeInput.toView bitsOf
    Prod.fst (fun y => mk (.ofView y)) (fun y => (fst y).toView) fun y =>
      congrArg ZicclsmBytecodeOutput.toView (fst_mk (.ofView y))

/-- **The draw of `γ` is certified** with error `1 / |F|`: true input claims give the claim after
the draw at every draw (`cubeSum_summand`), and from false input claims the draw makes it true
with probability at most `1 / |F|` (`draw_bound`). The mirror claim and the port claims do not
depend on the draw. -/
theorem zicclsmBytecodeDraw_cert (PortPre : PortIn → O.Data → Prop) :
    (zicclsmBytecodeDraw adm bitsOf PortPre).Cert := by
  refine drawStage_cert (fun x d γ ⟨⟨h, mirror⟩, port⟩ =>
    ⟨port, adm.view.sumHolds_of_inputHolds _ h γ, mirror⟩) fun x d bad => ?_
  refine prob_le_of_not_imp (A := ZicclsmBytecode.InputHolds x.1 (bitsOf d))
    (B := BytecodeMirrorRestricted adm.layout x.1.r₃ (bitsOf d) ∧ PortPre x.2 d)
    (fun h => bad ⟨⟨h.1, h.2.1⟩, h.2.2⟩) (fun _ h => ⟨h.2.2, h.1⟩) fun h => ?_
  exact (prEvent_mono _ _ _ fun _ h => h.2.1).trans (draw_bound x.1 (bitsOf d) h)

/-- **The mask-2 halt check is certified** with error zero: on a true `FinalRowHalts` the check
succeeds (`zicclsmHaltCheck_iff`) and the stage forwards the other input claims unchanged, and a
successful check gives `FinalRowHalts`. -/
theorem zicclsmHaltCheckStage_cert (PortPre : PortIn → O.Data → Prop) :
    (zicclsmHaltCheckStage adm bitsOf PortPre).Cert :=
  adm.view.haltCheckStage_cert id _

/-- **The plain stage is certified**: the halt check, the draw of `γ`, then the batch with its
mirror side, from the input claims, the mirror claim and the claimed halt to the true address
claim and the vanishing bytecode mirror residuals at `a_bc`. -/
theorem memoryBytecodeZicclsmPlainStage_cert {counts : DrawCounts} (K : Type) [Inhabited K]
    (Field : OccupiedSlot adm.occupancy → Type) :
    (memoryBytecodeZicclsmPlainStage adm bitsOf (PortIn := PortIn) (counts := counts) K
      Field).Cert :=
  Stage.Cert.seq (input := id) (zicclsmHaltCheckStage_cert adm bitsOf _)
    (Stage.Cert.seq (input := id) (zicclsmBytecodeDraw_cert adm bitsOf _)
      ((zicclsmBytecodeBatch adm bitsOf _ Prod.fst).stageWithSide_cert
        (zicclsmBytecodeBatch_memberFacts adm bitsOf _ Prod.fst fun _ => rfl) _) fun y d =>
      (iff_of_eq (true_and _)).trans (and_congr Iff.rfl
        (bytecodeMirrorPoly_eq_zero_iff adm.layout y.claims.1.r₃ (bitsOf d)).symm))
    fun _ _ => Iff.rfl

variable {counts : DrawCounts} (G : Geometry adm.occupancy counts) {K : Type}
  (keyOf : PortIn → K)
  (pubOf : PortIn → (s : OccupiedSlot adm.occupancy) →
    Publics (adm.occupancy.dim s.1) (counts.cycle s.1) (counts.base s.1))
  (table : G.DrawnTables O K)

/-- **The port draw beside the address claims is certified** at the error of the port draw: the
draw passes the address claims on (`drawStage_keeps`). -/
theorem zicclsmPortsDraw_cert : (zicclsmPortsDraw adm bitsOf G keyOf pubOf table).Cert :=
  Stage.Cert.besideKept (portsDrawStage_cert _) (drawStage_keeps id) _

/-- **The hosted stage is certified**: the halt check, the draw of `γ`, the port draw, then the
address batch with the port members and the mirror side, from the input claims, the mirror
claim, the port claims and the claimed halt to the true address claim, the endpoint claims and
the vanishing bytecode mirror residuals at `a_bc`. -/
theorem memoryBytecodeZicclsmHostedStage_cert :
    (memoryBytecodeZicclsmHostedStage adm bitsOf G keyOf pubOf table).Cert := by
  have batch : ((zicclsmHostedBatch adm bitsOf G keyOf pubOf table).stageWithSide
      (hostExtendSide (zicclsmBytecodeMirror adm bitsOf id id fun _ => rfl))).Cert :=
    hostExtend_stageWithSide_cert
      (zicclsmBytecodeBatch_memberFacts adm bitsOf (PortIn := PortIn) id id fun _ => rfl)
      (straddlePortGroup_memberFacts _) (.inl rfl) _
  have tail : ((zicclsmPortsDraw adm bitsOf G keyOf pubOf table).seq
      ((zicclsmHostedBatch adm bitsOf G keyOf pubOf table).stageWithSide
        (hostExtendSide (zicclsmBytecodeMirror adm bitsOf id id fun _ => rfl)))
      fun w => (w.claims, w)).Cert := by
    refine Stage.Cert.seq (zicclsmPortsDraw_cert adm bitsOf G keyOf pubOf table) batch fun y d => ?_
    have side : (∀ c, (hostExtendSide
        (G := straddlePortGroup (zicclsmPortModel adm G keyOf pubOf table))
        (zicclsmBytecodeMirror adm bitsOf id id fun _ => rfl)).poly (y.claims, y) d c = 0) ↔
        BytecodeMirrorRestricted adm.layout y.claims.claims.1.r₃ (bitsOf d) :=
      (forall_congr' fun _ => (MvPolynomial.rename_injective _
        (MemberWindow.last _ _).injective).eq_iff' (map_zero _)).trans
        (bytecodeMirrorPoly_eq_zero_iff adm.layout _ _)
    exact ⟨fun ⟨members, sum, mirror⟩ => ⟨⟨sum, members⟩, side.2 mirror⟩,
      fun ⟨⟨sum, members⟩, mirror⟩ => ⟨members, sum, side.1 mirror⟩⟩
  exact Stage.Cert.seq (zicclsmHaltCheckStage_cert adm bitsOf _)
    (Stage.Cert.seq (zicclsmBytecodeDraw_cert adm bitsOf _) tail fun y d =>
      and_congr (portGapsVanish_iff (adm := adm) (G := G) (keyOf := keyOf) (pubOf := pubOf)
        (table := table) ..) Iff.rfl)
    fun _ _ => Iff.rfl

/-- **`memory.bytecode` for `RV64I_Zicclsm` is certified**: with no straddle family it is the
plain stage, and with one the hosted stage. From true input claims, the claimed halt and, with a
family, the port claims included, every honest run accepts with true output claims; from false
input claims an accepting run ends with true output claims only through a bad draw of `γ`, a bad
port draw or a bad challenge of the batch. -/
theorem memoryBytecodeZicclsmStage_cert [Inhabited K] :
    (memoryBytecodeZicclsmStage adm bitsOf G keyOf pubOf table).Cert := by
  unfold memoryBytecodeZicclsmStage
  split
  · exact memoryBytecodeZicclsmHostedStage_cert adm bitsOf G keyOf pubOf table
  · exact memoryBytecodeZicclsmPlainStage_cert adm bitsOf K G.Field

/-! ## The errors -/

/-- **The error of the plain stage** is `(2b + 2) / |F|`: zero for the halt check, `1 / |F|` for
the draw of `γ` and `(2b + 1) / |F|` for the batch of `b` rounds of degree two. -/
theorem memoryBytecodeZicclsmPlainStage_errBound {counts : DrawCounts} (K : Type) [Inhabited K]
    (Field : OccupiedSlot adm.occupancy → Type) :
    (memoryBytecodeZicclsmPlainStage adm bitsOf (PortIn := PortIn) (counts := counts) K
      Field).errBound =
      (2 * adm.layout.logKBytecode + 2 : ℝ≥0∞) / Fintype.card F128 := by
  have q : (Fintype.card F128 : NNReal) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
  have degree (j) : (zicclsmBytecodeBatch adm bitsOf (PortIn := PortIn)
      (fun y => (y, ZicclsmBytecode.noEndpoints (counts := counts) (K := K) (Field := Field)))
        Prod.fst).degree j =
      2 := rfl
  have rounds : (zicclsmBytecodeBatch adm bitsOf (PortIn := PortIn)
      (fun y => (y, ZicclsmBytecode.noEndpoints (counts := counts) (K := K) (Field := Field)))
        Prod.fst).rounds =
      adm.layout.logKBytecode := rfl
  simp only [memoryBytecodeZicclsmPlainStage, zicclsmHaltCheckStage,
    BytecodeView.haltCheckStage, checkStage,
    zicclsmBytecodeDraw, Stage.seq, zero_add, drawStage, Batch.stageWithSide, BatchSpec.errBound,
    degree, Finset.sum_const, Finset.card_univ, Fintype.card_fin, rounds, nsmul_eq_mul,
    Nat.cast_ofNat, ENNReal.coe_div q]
  push_cast [div_eq_mul_inv]
  ring

/-- **With no family the error is that of the RV64I stage** at the same bytecode size. -/
theorem memoryBytecodeZicclsmPlainStage_errBound_eq {counts : DrawCounts} (K : Type)
    [Inhabited K]
    (Field : OccupiedSlot adm.occupancy → Type)
    (admitted : Verifier.Admitted) (bitsOf₀ : O.Data → BitTable admitted)
    (h : admitted.logKBytecode = adm.layout.logKBytecode) :
    (memoryBytecodeZicclsmPlainStage adm bitsOf (PortIn := PortIn) (counts := counts) K
      Field).errBound = (memoryBytecodeStage admitted bitsOf₀).errBound := by
  rw [memoryBytecodeZicclsmPlainStage_errBound, memoryBytecodeStage_errBound, h]

/-- **The error of the hosted stage** is at most `(M + 3 + 2 max(b, M + 1) + M (d + e)) / |F|`
when the port model has degree bounds `d` and `e` (`StraddlePortModel.DegreeBounds`, a hypothesis
here; `Geometry.degreeBounds` gives it for the concrete model when every family has at most `d`
cycle chunks and `e` base chunks): zero for
the halt check, `1 / |F|` for the draw of `γ`, `(M + 1) / |F|` for the port draw and at most
`(1 + 2 max(b, M + 1) + M (d + e)) / |F|` for the batch with the port members. -/
theorem memoryBytecodeZicclsmHostedStage_errBound_le {d e : ℕ}
    (DegreeBounds : (zicclsmPortModel adm G keyOf pubOf table).DegreeBounds d e) :
    (memoryBytecodeZicclsmHostedStage adm bitsOf G keyOf pubOf table).errBound ≤
      ((adm.occupancy.M + 3 + 2 * max adm.layout.logKBytecode (adm.occupancy.M + 1) +
        adm.occupancy.M * (d + e) : ℕ) : ℝ≥0∞) / Fintype.card F128 := by
  have batch := hostExtend_straddlePortGroup_errBound_le (zicclsmPortModel adm G keyOf pubOf table)
    (zicclsmBytecodeBatch adm bitsOf (PortIn := PortIn) id id) (fun _ => le_rfl) DegreeBounds
  rw [show (zicclsmBytecodeBatch adm bitsOf (PortIn := PortIn) id id).rounds =
    adm.layout.logKBytecode from rfl] at batch
  change 0 + ((Fintype.card F128 : ℝ≥0∞)⁻¹ + (((adm.occupancy.M + 1 : ℕ) : ℝ≥0∞) /
    Fintype.card F128 + (zicclsmHostedBatch adm bitsOf G keyOf pubOf table).errBound)) ≤ _
  refine (add_le_add le_rfl (add_le_add le_rfl (add_le_add le_rfl batch))).trans (le_of_eq ?_)
  simp only [div_eq_mul_inv]
  push_cast
  ring

/-! ## The verifier's checks -/

/-- The address batch of the stage with no family, which reports no endpoint values. -/
abbrev zicclsmPlainBatch (K : Type) [Inhabited K] (Field : OccupiedSlot adm.occupancy → Type) :
    Batch O (ZicclsmBytecodeState adm PortIn)
      (ZicclsmBytecodeOutput adm × Endpoints counts K Field) :=
  zicclsmBytecodeBatch adm bitsOf (fun y => (y, ZicclsmBytecode.noEndpoints)) Prod.fst

/-- **The transcript of the stage with no family**: the halt check sends and draws nothing, then
`γ`, `β`, the `b` rounds and `z_bc`. -/
def zicclsmPlainTranscript (K : Type) [Inhabited K] (Field : OccupiedSlot adm.occupancy → Type)
    (γ : ZicclsmBytecodeTerm adm → F128) (β : Unit → F128)
    (rounds : OracleTranscript (zicclsmPlainBatch adm bitsOf (PortIn := PortIn) (counts := counts) K
      Field).roundsSpec)
    (z : F128) :
    OracleTranscript (memoryBytecodeZicclsmPlainStage adm bitsOf (PortIn := PortIn)
      (counts := counts) K Field).spec :=
  (zicclsmHaltCheckStage adm bitsOf fun _ _ => True).seqTranscript (input := id)
    ((zicclsmBytecodeDraw adm bitsOf fun _ _ => True).seq
      ((zicclsmPlainBatch adm bitsOf K Field).stageWithSide
        (zicclsmBytecodeMirror adm bitsOf (fun y => (y, ZicclsmBytecode.noEndpoints)) Prod.fst
          fun _ => rfl)) id)
    ⟨⟩ ((zicclsmBytecodeDraw adm bitsOf fun _ _ => True).seqTranscript (input := id)
      (zicclsmPlainBatch adm bitsOf K Field).stage ⟨γ, ⟨⟩⟩
      ((zicclsmPlainBatch adm bitsOf K Field).transcript β rounds z))

/-- The checks of the address reduction with no family: `eval_memoryBytecodeZicclsmPlain`
without the halt check. -/
private theorem eval_zicclsmPlainAddress (K : Type) [Inhabited K]
    (Field : OccupiedSlot adm.occupancy → Type) (x : ZicclsmBytecodeInput adm × PortIn)
    (d : O.Data) (γ : ZicclsmBytecodeTerm adm → F128) (β : Unit → F128)
    (rounds : OracleTranscript (zicclsmPlainBatch adm bitsOf (PortIn := PortIn) (counts := counts) K
      Field).roundsSpec)
    (z : F128) :
    (((zicclsmBytecodeDraw adm bitsOf fun _ _ => True).seq
        ((zicclsmPlainBatch adm bitsOf K Field).stageWithSide
          (zicclsmBytecodeMirror adm bitsOf (fun y => (y, ZicclsmBytecode.noEndpoints)) Prod.fst
            fun _ => rfl)) id).script x).eval d
        ((zicclsmBytecodeDraw adm bitsOf fun _ _ => True).seqTranscript (input := id)
          (zicclsmPlainBatch adm bitsOf K Field).stage ⟨γ, ⟨⟩⟩
          ((zicclsmPlainBatch adm bitsOf K Field).transcript β rounds z)) =
      let B := zicclsmPlainBatch adm bitsOf (PortIn := PortIn) (counts := counts) K Field
      let σ := β () * ZicclsmBytecode.inputClaim x.1 γ
      let tr := B.decode σ rounds
      let a : Fin adm.layout.logKBytecode → F128 := B.point tr
      (B.roundChecks σ tr ++
          [⟨"terminal", decide (B.finalValue σ tr = β () * (z + γ (.inl .kappa) *
            ZicclsmBytecode.eqFinalAt a * ZicclsmBytecode.variantColumnSum a))⟩],
        (⟨x.1, γ, a, z⟩, ZicclsmBytecode.noEndpoints), d) := by
  refine (eval_drawStage_seq (zicclsmPlainBatch adm bitsOf K Field) id x d γ β rounds z).trans ?_
  have one (f : (zicclsmPlainBatch adm bitsOf (PortIn := PortIn) (counts := counts) K
      Field).Member → F128) : ∑ m, f m = f () :=
    Fintype.sum_unique (ι := Unit) f
  simp only [BatchSpec.Terminal, BatchSpec.residual, BatchSpec.combinedClaim, one,
    show (zicclsmPlainBatch adm bitsOf (PortIn := PortIn) (counts := counts) K Field).deferred =
      none from rfl, ne_eq, not_true_eq_false, false_or, Option.map_none]
  erw [BatchSpec.expected_of_full _ (fun _ => rfl) rfl, one]
  rfl

/-- **The verifier's checks with no family**, in transcript order: the mask-2 halt check
`"public halt"`, then the round checks of the `b` rounds from `σ = β · c_in` (each coefficient of
`X` recovered from its target), which give `a_bc` and `v'`, then

`"terminal"`: `v' = β · (z_bc + γ_κ · eq(f, a_bc) · Σ_y col_y(a_bc))`,

with `f` the final row and `col_y` the variant columns of the mask-2 rows. It outputs `z_bc` at
`a_bc` with `γ` and no endpoint values. The round checks pass on every transcript, so the halt
check and the terminal check are the tests. This is `eval_memoryBytecode` on the mask-2 rows.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::check_public_halt`
(lines 325-349) and `native_terminal` (lines 1039-1055), with the term of
`crates/binary-jolt-verifier/src/claims/bytecode_read.rs::BytecodeReadAddressSymbolic::output_value`
(lines 487-511) -/
theorem eval_memoryBytecodeZicclsmPlain (K : Type) [Inhabited K]
    (Field : OccupiedSlot adm.occupancy → Type) (x : ZicclsmBytecodeInput adm × PortIn)
    (d : O.Data) (γ : ZicclsmBytecodeTerm adm → F128) (β : Unit → F128)
    (rounds : OracleTranscript (zicclsmPlainBatch adm bitsOf (PortIn := PortIn) (counts := counts) K
      Field).roundsSpec)
    (z : F128) :
    ((memoryBytecodeZicclsmPlainStage adm bitsOf K Field).script x).eval d
        (zicclsmPlainTranscript adm bitsOf K Field γ β rounds z) =
      let B := zicclsmPlainBatch adm bitsOf (PortIn := PortIn) (counts := counts) K Field
      let σ := β () * ZicclsmBytecode.inputClaim x.1 γ
      let tr := B.decode σ rounds
      let a : Fin adm.layout.logKBytecode → F128 := B.point tr
      (⟨"public halt", zicclsmHaltCheck adm⟩ :: (B.roundChecks σ tr ++
          [⟨"terminal", decide (B.finalValue σ tr = β () * (z + γ (.inl .kappa) *
            ZicclsmBytecode.eqFinalAt a * ZicclsmBytecode.variantColumnSum a))⟩]),
        (⟨x.1, γ, a, z⟩, ZicclsmBytecode.noEndpoints), d) := by
  dsimp -zeta only [memoryBytecodeZicclsmPlainStage, zicclsmPlainTranscript]
  refine (Stage.eval_seq (zicclsmHaltCheckStage adm bitsOf fun _ _ => True) _ id x d ⟨⟩ _).trans
    ?_
  exact congrArg (fun r : List Choreo.VerifierCheck × _ × O.Data =>
    (⟨"public halt", zicclsmHaltCheck adm⟩ :: r.1, r.2.1, r.2.2))
    (eval_zicclsmPlainAddress adm bitsOf K Field x d γ β rounds z)

end BinaryJoltQed.Piop.Stages
