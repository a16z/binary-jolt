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
* `eval_memoryBytecodeZicclsmHosted`: with a family, the verifier's checks are the mask-2 halt
  check, the round checks from `σ = β_bc c_in + Σ_m β_m v_m` and the terminal check
  `v' = zicclsmHostedTerminalValue`, the native term and the port terminals, each times its idle
  factor.
* `eval_memoryBytecodeZicclsmStage_of_any`, `eval_memoryBytecodeZicclsmStage_of_any_eq_false`:
  the checks of the stage by occupancy, one lemma per branch.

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
  (E : Grouping G) (table : G.LaneTables O K) (hT : table.Aliased E)

/-- **The port draw beside the address claims is certified** at the error of the port draw: the
draw passes the address claims on (`drawStage_keeps`). -/
theorem zicclsmPortsDraw_cert : (zicclsmPortsDraw adm bitsOf G keyOf pubOf E table hT).Cert :=
  Stage.Cert.besideKept (portsDrawStage_cert _) (drawStage_keeps id) _

/-- **The hosted stage is certified**: the halt check, the draw of `γ`, the port draw, then the
address batch with the port members and the mirror side, from the input claims, the mirror
claim, the port claims and the claimed halt to the true address claim, the endpoint claims and
the vanishing bytecode mirror residuals at `a_bc`. -/
theorem memoryBytecodeZicclsmHostedStage_cert :
    (memoryBytecodeZicclsmHostedStage adm bitsOf G keyOf pubOf E table hT).Cert := by
  have batch : ((zicclsmHostedBatch adm bitsOf G keyOf pubOf E table hT).stageWithSide
      (hostExtendSide (zicclsmBytecodeMirror adm bitsOf id id fun _ => rfl))).Cert :=
    hostExtend_stageWithSide_cert
      (zicclsmBytecodeBatch_memberFacts adm bitsOf (PortIn := PortIn) id id fun _ => rfl)
      (straddlePortGroup_memberFacts _) (.inl rfl) _
  have tail : ((zicclsmPortsDraw adm bitsOf G keyOf pubOf E table hT).seq
      ((zicclsmHostedBatch adm bitsOf G keyOf pubOf E table hT).stageWithSide
        (hostExtendSide (zicclsmBytecodeMirror adm bitsOf id id fun _ => rfl)))
      fun w => (w.claims, w)).Cert := by
    refine Stage.Cert.seq (zicclsmPortsDraw_cert adm bitsOf G keyOf pubOf E table hT) batch
      fun y d => ?_
    have side : (∀ c, (hostExtendSide
        (G := straddlePortGroup (zicclsmPortModel adm G keyOf pubOf E table hT))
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
    (memoryBytecodeZicclsmStage adm bitsOf G keyOf pubOf E table hT).Cert := by
  unfold memoryBytecodeZicclsmStage
  split
  · exact memoryBytecodeZicclsmHostedStage_cert adm bitsOf G keyOf pubOf E table hT
  · exact memoryBytecodeZicclsmPlainStage_cert adm bitsOf K E.Sent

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
    (DegreeBounds : (zicclsmPortModel adm G keyOf pubOf E table hT).DegreeBounds d e) :
    (memoryBytecodeZicclsmHostedStage adm bitsOf G keyOf pubOf E table hT).errBound ≤
      ((adm.occupancy.M + 3 + 2 * max adm.layout.logKBytecode (adm.occupancy.M + 1) +
        adm.occupancy.M * (d + e) : ℕ) : ℝ≥0∞) / Fintype.card F128 := by
  have batch :=
    hostExtend_straddlePortGroup_errBound_le (zicclsmPortModel adm G keyOf pubOf E table hT)
    (zicclsmBytecodeBatch adm bitsOf (PortIn := PortIn) id id) (fun _ => le_rfl) DegreeBounds
  rw [show (zicclsmBytecodeBatch adm bitsOf (PortIn := PortIn) id id).rounds =
    adm.layout.logKBytecode from rfl] at batch
  change 0 + ((Fintype.card F128 : ℝ≥0∞)⁻¹ + (((adm.occupancy.M + 1 : ℕ) : ℝ≥0∞) /
    Fintype.card F128 + (zicclsmHostedBatch adm bitsOf G keyOf pubOf E table hT).errBound)) ≤ _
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
(lines 325-349) and `native_terminal` (lines 1046-1062), with the term of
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

/-! ## The verifier's checks with a straddle family -/

section HostExtend

variable {In₀ Out₀ In₁ Out₁ : Type}

/-- **The combined claim of an extended batch** splits by block: `σ = Σ_m β_m v_m + Σ_h β_h v_h`
over the native members `m` and the members `h` of the hosted group. -/
theorem hostExtend_combinedClaim (base : Batch O In₀ Out₀) (G : HostedGroup O In₁ Out₁)
    (y : In₀ × In₁) (β : base.Member ⊕ G.Member → F128) :
    (hostExtend base G).combinedClaim y β =
      ∑ m, β (.inl m) * base.claim y.1 m + ∑ m, β (.inr m) * G.claim y.2 m :=
  Fintype.sum_sum_type _

/-- **The expected final value of an extended batch with no deferred member** splits by block:
each native member `m` contributes `β_m · s(r) · s_m(a) · t_m(a)` at the native point `a`, the
last `n` coordinates of `r`, with `s(r)` the idle factor of the native block; each member `h` of
the group contributes `β_h · s_P(r) · s_h(ρ) · t_h(ρ)` at the group's point `ρ`, the last `n_h`
coordinates, with `s_P(r)` the idle factor of the group's block.
`crates/binary-jolt-verifier/src/stages/engine.rs::verify` (lines 740-783) -/
theorem hostExtend_expected (base : Batch O In₀ Out₀) (G : HostedGroup O In₁ Out₁)
    (hb : base.deferred = none) (hg : G.deferred = none) (y : In₀ × In₁)
    (r : Fin (max base.rounds G.rounds) → F128) (β : base.Member ⊕ G.Member → F128)
    (sent : base.SentOut × G.SentOut) :
    (hostExtend base G).expected y r β sent =
      ∑ m, β (.inl m) * ((MemberWindow.last _ (le_max_left _ G.rounds)).idleScale r *
          (base.window m).idleScale ((MemberWindow.last _ (le_max_left _ G.rounds)).point r)) *
        base.term y.1 (base.points y.1 ((MemberWindow.last _ (le_max_left _ G.rounds)).point r))
          sent.1 m +
      ∑ m, β (.inr m) * ((MemberWindow.last _ (le_max_right base.rounds _)).idleScale r *
          (G.window m).idleScale ((MemberWindow.last _ (le_max_right base.rounds _)).point r)) *
        G.term y.2 ((MemberWindow.last _ (le_max_right base.rounds _)).point r) sent.2 m := by
  have none : (hostExtend base G).deferred = none :=
    (hostExtend_deferred_eq_none base G).2 ⟨hb, hg⟩
  simp only [BatchSpec.expected, none, reduceCtorEq, ↓reduceIte]
  change ∑ m : base.Member ⊕ G.Member, β m * ((hostExtend base G).window m).idleScale r *
    (hostExtend base G).term y ((hostExtend base G).points y r) sent m = _
  rw [Fintype.sum_sum_type]
  exact congrArg₂ (· + ·)
    (Finset.sum_congr rfl fun m _ =>
      congrArg (β (.inl m) * · * _) (hostExtend_idleScale_inl base G m r))
    (Finset.sum_congr rfl fun m _ =>
      congrArg (β (.inr m) * · * _) (hostExtend_idleScale_inr base G m r))

/-- **The expected final value of an extended batch whose native members have full windows**:
`hostExtend_expected` with the native idle factor `s_m(a) = 1`. -/
theorem hostExtend_expected_of_full (base : Batch O In₀ Out₀) (G : HostedGroup O In₁ Out₁)
    (full : ∀ m, base.window m = MemberWindow.full) (hb : base.deferred = none)
    (hg : G.deferred = none) (y : In₀ × In₁) (r : Fin (max base.rounds G.rounds) → F128)
    (β : base.Member ⊕ G.Member → F128) (sent : base.SentOut × G.SentOut) :
    (hostExtend base G).expected y r β sent =
      ∑ m, β (.inl m) * (MemberWindow.last _ (le_max_left _ G.rounds)).idleScale r *
        base.term y.1 (base.points y.1 ((MemberWindow.last _ (le_max_left _ G.rounds)).point r))
          sent.1 m +
      ∑ m, β (.inr m) * ((MemberWindow.last _ (le_max_right base.rounds _)).idleScale r *
          (G.window m).idleScale ((MemberWindow.last _ (le_max_right base.rounds _)).point r)) *
        G.term y.2 ((MemberWindow.last _ (le_max_right base.rounds _)).point r) sent.2 m := by
  rw [hostExtend_expected base G hb hg]
  exact congrArg (· + _) (Finset.sum_congr rfl fun m _ => congrArg (· * _)
    (congrArg (β (.inl m) * ·) ((congrArg (_ * ·) ((congrArg (MemberWindow.idleScale · _)
      (full m)).trans (MemberWindow.idleScale_full _))).trans (mul_one _))))

end HostExtend

/-- **The transcript of the stage with a family**: the halt check sends and draws nothing, then
`γ`, the port draw `c`, the coefficients `β` of the native member and the port members, the
`max(b, M + 1)` rounds, and the sent values: `z_bc` and the endpoint values. -/
def zicclsmHostedTranscript (γ : ZicclsmBytecodeTerm adm → F128)
    (c : PortsDraw adm.occupancy counts)
    (β : (zicclsmHostedBatch adm bitsOf G keyOf pubOf E table hT).Member → F128)
    (rounds : OracleTranscript (zicclsmHostedBatch adm bitsOf G keyOf pubOf E table hT).roundsSpec)
    (sent : (zicclsmHostedBatch adm bitsOf G keyOf pubOf E table hT).SentOut) :
    OracleTranscript (memoryBytecodeZicclsmHostedStage adm bitsOf G keyOf pubOf E table hT).spec :=
  (zicclsmHaltCheckStage adm bitsOf (PortGapsVanish adm G keyOf pubOf table.affine)).seqTranscript
    (input := id)
    ((zicclsmBytecodeDraw adm bitsOf (PortGapsVanish adm G keyOf pubOf table.affine)).seq
      ((zicclsmPortsDraw adm bitsOf G keyOf pubOf E table hT).seq
        ((zicclsmHostedBatch adm bitsOf G keyOf pubOf E table hT).stageWithSide
          (hostExtendSide (zicclsmBytecodeMirror adm bitsOf id id fun _ => rfl)))
        fun w => (w.claims, w)) id) ⟨⟩
    ((zicclsmBytecodeDraw adm bitsOf (PortGapsVanish adm G keyOf pubOf table.affine)).seqTranscript
      (input := id)
      ((zicclsmPortsDraw adm bitsOf G keyOf pubOf E table hT).seq
        ((zicclsmHostedBatch adm bitsOf G keyOf pubOf E table hT).stageWithSide
          (hostExtendSide (zicclsmBytecodeMirror adm bitsOf id id fun _ => rfl)))
        fun w => (w.claims, w)) ⟨γ, ⟨⟩⟩
      ((zicclsmPortsDraw adm bitsOf G keyOf pubOf E table hT).seqTranscript
        (input := fun w => (w.claims, w))
        (zicclsmHostedBatch adm bitsOf G keyOf pubOf E table hT).stage ⟨c, ⟨⟩⟩
        ((zicclsmHostedBatch adm bitsOf G keyOf pubOf E table hT).transcript β rounds sent)))

/-- **The combined claim of the stage with a family**, the value the rounds start from:
`σ = β_bc · c_in + Σ_m β_m · v_m`, over the port members `m` of the declared families, where
`c_in = Σ_t γ_t c_t` is the combined input claim and `v_m` the claim of member `m` at the port
draw `c`.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/members.rs::member_targets`
(lines 155-160) -/
def zicclsmHostedClaim (x : ZicclsmBytecodeInput adm × PortIn)
    (γ : ZicclsmBytecodeTerm adm → F128) (c : PortsDraw adm.occupancy counts)
    (β : (zicclsmHostedBatch adm bitsOf G keyOf pubOf E table hT).Member → F128) : F128 :=
  β (Sum.inl ()) * ZicclsmBytecode.inputClaim x.1 γ +
    ∑ m, β (Sum.inr m) * (zicclsmPortModel adm G keyOf pubOf E table hT).claim ⟨⟨x, γ⟩, c⟩ m

/-- **The terminal value of the stage with a family** at the batch point `r` of
`N = max(b, M + 1)` coordinates, the value the last round must reach:

`β_bc · s_bc(r) · (z_bc + γ_κ · eq(f, a_bc) · Σ_y col_y(a_bc))`
`+ Σ_m β_m · s_P(r) · s_m(ρ) · t_m(ρ, e)`,

with `a_bc` the last `b` coordinates of `r` and `s_bc(r) = Π_{j < N - b} (1 - r_j)` the idle
factor of the native block, `ρ` the last `M + 1` coordinates and
`s_P(r) = Π_{j < N - M - 1} (1 - r_j)` the idle factor of the port block, `s_m` the idle factor of
member `m` in the port rounds, and `t_m(ρ, e)` the terminal of member `m` from the endpoint
values `e`. No member defers.
`crates/binary-jolt-verifier/src/stages/engine.rs::verify` (lines 748-753 and 779-783) -/
def zicclsmHostedTerminalValue (x : ZicclsmBytecodeInput adm × PortIn)
    (γ : ZicclsmBytecodeTerm adm → F128) (c : PortsDraw adm.occupancy counts)
    (β : (zicclsmHostedBatch adm bitsOf G keyOf pubOf E table hT).Member → F128)
    (r : Fin (max adm.layout.logKBytecode (adm.occupancy.M + 1)) → F128) (z : F128)
    (e : (s : OccupiedSlot adm.occupancy) → E.Sent s → F128) : F128 :=
  let native := MemberWindow.last adm.layout.logKBytecode (le_max_left _ (adm.occupancy.M + 1))
  let ports := MemberWindow.last (adm.occupancy.M + 1) (le_max_right adm.layout.logKBytecode _)
  let a : Fin adm.layout.logKBytecode → F128 := native.point r
  let ρ := ports.point r
  β (Sum.inl ()) * native.idleScale r * (z + γ (.inl .kappa) * ZicclsmBytecode.eqFinalAt a *
      ZicclsmBytecode.variantColumnSum a) +
    ∑ m : Member adm.occupancy, β (Sum.inr m) * (ports.idleScale r * m.window.idleScale ρ) *
      (zicclsmPortModel adm G keyOf pubOf E table hT).term ⟨⟨x, γ⟩, c⟩ ρ e m

private theorem zicclsmBytecode_sum_unit
    (f : (zicclsmBytecodeBatch adm bitsOf (PortIn := PortIn) id id).Member → F128) :
    ∑ m, f m = f () :=
  Fintype.sum_unique (ι := Unit) f

/-- The combined claim of the batch with the port members is `zicclsmHostedClaim`. -/
private theorem zicclsmHosted_combinedClaim (x : ZicclsmBytecodeInput adm × PortIn)
    (γ : ZicclsmBytecodeTerm adm → F128) (c : PortsDraw adm.occupancy counts)
    (β : (zicclsmHostedBatch adm bitsOf G keyOf pubOf E table hT).Member → F128) :
    (zicclsmHostedBatch adm bitsOf G keyOf pubOf E table hT).combinedClaim
        (⟨x, γ⟩, ⟨⟨x, γ⟩, c⟩) β =
      zicclsmHostedClaim adm bitsOf G keyOf pubOf E table hT x γ c β := by
  refine (hostExtend_combinedClaim (zicclsmBytecodeBatch adm bitsOf (PortIn := PortIn) id id)
    (straddlePortGroup (zicclsmPortModel adm G keyOf pubOf E table hT)) _ β).trans ?_
  rw [zicclsmBytecode_sum_unit]
  rfl

/-- The terminal check of the batch with the port members is `v' = zicclsmHostedTerminalValue`. -/
private theorem zicclsmHosted_terminal_iff (x : ZicclsmBytecodeInput adm × PortIn)
    (γ : ZicclsmBytecodeTerm adm → F128) (c : PortsDraw adm.occupancy counts)
    (β : (zicclsmHostedBatch adm bitsOf G keyOf pubOf E table hT).Member → F128)
    (r : Fin (max adm.layout.logKBytecode (adm.occupancy.M + 1)) → F128) (v : F128)
    (sent : (zicclsmHostedBatch adm bitsOf G keyOf pubOf E table hT).SentOut) :
    (zicclsmHostedBatch adm bitsOf G keyOf pubOf E table hT).Terminal (⟨x, γ⟩, ⟨⟨x, γ⟩, c⟩) r β v
        sent ↔
      v = zicclsmHostedTerminalValue adm bitsOf G keyOf pubOf E table hT x γ c β r sent.1
        sent.2 := by
  refine (or_iff_right (not_not_intro
    (rfl : (zicclsmHostedBatch adm bitsOf G keyOf pubOf E table hT).deferred = none))).trans
    (Eq.congr_right ((hostExtend_expected_of_full
      (zicclsmBytecodeBatch adm bitsOf (PortIn := PortIn) id id)
      (straddlePortGroup (zicclsmPortModel adm G keyOf pubOf E table hT)) (fun _ => rfl) rfl rfl _
      r β
      sent).trans ?_))
  rw [zicclsmBytecode_sum_unit]
  rfl

/-- The output claims of the batch with the port members: the address output with `z_bc` at the
native point, and the endpoints at the port point with the endpoint values. -/
private theorem zicclsmHosted_makeOutput (x : ZicclsmBytecodeInput adm × PortIn)
    (γ : ZicclsmBytecodeTerm adm → F128) (c : PortsDraw adm.occupancy counts)
    (β : (zicclsmHostedBatch adm bitsOf G keyOf pubOf E table hT).Member → F128)
    (r : Fin (max adm.layout.logKBytecode (adm.occupancy.M + 1)) → F128) (v : F128)
    (sent : (zicclsmHostedBatch adm bitsOf G keyOf pubOf E table hT).SentOut) :
    (zicclsmHostedBatch adm bitsOf G keyOf pubOf E table hT).makeOutput (⟨x, γ⟩, ⟨⟨x, γ⟩, c⟩)
        ((zicclsmHostedBatch adm bitsOf G keyOf pubOf E table hT).points (⟨x, γ⟩, ⟨⟨x, γ⟩, c⟩) r) β
        sent ((zicclsmHostedBatch adm bitsOf G keyOf pubOf E table hT).residual
          (⟨x, γ⟩, ⟨⟨x, γ⟩, c⟩) r β v sent) =
      (⟨x.1, γ, (MemberWindow.last adm.layout.logKBytecode
          (le_max_left _ (adm.occupancy.M + 1))).point r, sent.1⟩,
        ⟨keyOf x.2, c, (MemberWindow.last (adm.occupancy.M + 1)
          (le_max_right adm.layout.logKBytecode _)).point r, sent.2⟩) :=
  rfl

/-- The halt check followed by a stage `s₂`: the check `"public halt"`, then the checks of `s₂`
on the same input. -/
private theorem eval_zicclsmHaltCheck_seq {Out : Type} (PortPre : PortIn → O.Data → Prop)
    (s₂ : Stage O (ZicclsmBytecodeInput adm × PortIn) Out) (x : ZicclsmBytecodeInput adm × PortIn)
    (d : O.Data) (tr₂ : OracleTranscript s₂.spec) :
    (((zicclsmHaltCheckStage adm bitsOf PortPre).seq s₂ id).script x).eval d
        ((zicclsmHaltCheckStage adm bitsOf PortPre).seqTranscript (input := id) s₂
          ⟨⟩ tr₂) =
      (⟨"public halt", zicclsmHaltCheck adm⟩ :: ((s₂.script x).eval d tr₂).1,
        ((s₂.script x).eval d tr₂).2) :=
  (Stage.eval_seq (zicclsmHaltCheckStage adm bitsOf PortPre) s₂ id x d ⟨⟩ tr₂).trans rfl

/-- The checks of the port draw and the batch with a family: `eval_memoryBytecodeZicclsmHosted`
after the halt check and the draw of `γ`. -/
private theorem eval_zicclsmHostedPorts (x : ZicclsmBytecodeInput adm × PortIn) (d : O.Data)
    (γ : ZicclsmBytecodeTerm adm → F128) (c : PortsDraw adm.occupancy counts)
    (β : (zicclsmHostedBatch adm bitsOf G keyOf pubOf E table hT).Member → F128)
    (rounds : OracleTranscript (zicclsmHostedBatch adm bitsOf G keyOf pubOf E table hT).roundsSpec)
    (z : F128) (e : (s : OccupiedSlot adm.occupancy) → E.Sent s → F128) :
    (((zicclsmPortsDraw adm bitsOf G keyOf pubOf E table hT).seq
        (zicclsmHostedBatch adm bitsOf G keyOf pubOf E table hT).stage
        fun w => (w.claims, w)).script ⟨x, γ⟩).eval d
        ((zicclsmPortsDraw adm bitsOf G keyOf pubOf E table hT).seqTranscript
          (input := fun w => (w.claims, w))
          (zicclsmHostedBatch adm bitsOf G keyOf pubOf E table hT).stage ⟨c, ⟨⟩⟩
          ((zicclsmHostedBatch adm bitsOf G keyOf pubOf E table hT).transcript β rounds (z, e))) =
      let B := zicclsmHostedBatch adm bitsOf G keyOf pubOf E table hT
      let σ := zicclsmHostedClaim adm bitsOf G keyOf pubOf E table hT x γ c β
      let tr := B.decode σ rounds
      let r := B.point tr
      (B.roundChecks σ tr ++
          [⟨"terminal", decide (B.finalValue σ tr =
            zicclsmHostedTerminalValue adm bitsOf G keyOf pubOf E table hT x γ c β r z e)⟩],
        (⟨x.1, γ, (MemberWindow.last adm.layout.logKBytecode
          (le_max_left _ (adm.occupancy.M + 1))).point r, z⟩,
          ⟨keyOf x.2, c, (MemberWindow.last (adm.occupancy.M + 1)
            (le_max_right adm.layout.logKBytecode _)).point r, e⟩), d) := by
  refine (eval_drawStage_seq (zicclsmHostedBatch adm bitsOf G keyOf pubOf E table hT)
    (fun w => (w.claims, w)) ⟨x, γ⟩ d c β rounds (z, e)).trans ?_
  dsimp only
  rw [zicclsmHosted_combinedClaim]
  exact Prod.ext (congrArg (fun b => _ ++ [({ name := "terminal", holds := b } :
      Choreo.VerifierCheck)]) (decide_eq_decide.mpr
      (zicclsmHosted_terminal_iff adm bitsOf G keyOf pubOf E table hT x γ c β _ _ (z, e))))
    (Prod.ext (zicclsmHosted_makeOutput adm bitsOf G keyOf pubOf E table hT x γ c β _ _ (z, e)) rfl)

/-- The checks after the halt check with a family. -/
private theorem eval_zicclsmHostedAddress (x : ZicclsmBytecodeInput adm × PortIn) (d : O.Data)
    (γ : ZicclsmBytecodeTerm adm → F128) (c : PortsDraw adm.occupancy counts)
    (β : (zicclsmHostedBatch adm bitsOf G keyOf pubOf E table hT).Member → F128)
    (rounds : OracleTranscript (zicclsmHostedBatch adm bitsOf G keyOf pubOf E table hT).roundsSpec)
    (z : F128) (e : (s : OccupiedSlot adm.occupancy) → E.Sent s → F128) :
    (((zicclsmBytecodeDraw adm bitsOf (PortGapsVanish adm G keyOf pubOf table.affine)).seq
        ((zicclsmPortsDraw adm bitsOf G keyOf pubOf E table hT).seq
          ((zicclsmHostedBatch adm bitsOf G keyOf pubOf E table hT).stageWithSide
            (hostExtendSide (zicclsmBytecodeMirror adm bitsOf id id fun _ => rfl)))
          fun w => (w.claims, w)) id).script x).eval d
        ((zicclsmBytecodeDraw adm bitsOf
            (PortGapsVanish adm G keyOf pubOf table.affine)).seqTranscript (input := id)
          ((zicclsmPortsDraw adm bitsOf G keyOf pubOf E table hT).seq
            ((zicclsmHostedBatch adm bitsOf G keyOf pubOf E table hT).stageWithSide
              (hostExtendSide (zicclsmBytecodeMirror adm bitsOf id id fun _ => rfl)))
            fun w => (w.claims, w)) ⟨γ, ⟨⟩⟩
          ((zicclsmPortsDraw adm bitsOf G keyOf pubOf E table hT).seqTranscript
            (input := fun w => (w.claims, w))
            (zicclsmHostedBatch adm bitsOf G keyOf pubOf E table hT).stage ⟨c, ⟨⟩⟩
            ((zicclsmHostedBatch adm bitsOf G keyOf pubOf E table hT).transcript β rounds
              (z, e)))) =
      let B := zicclsmHostedBatch adm bitsOf G keyOf pubOf E table hT
      let σ := zicclsmHostedClaim adm bitsOf G keyOf pubOf E table hT x γ c β
      let tr := B.decode σ rounds
      let r := B.point tr
      (B.roundChecks σ tr ++
          [⟨"terminal", decide (B.finalValue σ tr =
            zicclsmHostedTerminalValue adm bitsOf G keyOf pubOf E table hT x γ c β r z e)⟩],
        (⟨x.1, γ, (MemberWindow.last adm.layout.logKBytecode
          (le_max_left _ (adm.occupancy.M + 1))).point r, z⟩,
          ⟨keyOf x.2, c, (MemberWindow.last (adm.occupancy.M + 1)
            (le_max_right adm.layout.logKBytecode _)).point r, e⟩), d) := by
  refine (Stage.eval_seq (zicclsmBytecodeDraw adm bitsOf
    (PortGapsVanish adm G keyOf pubOf table.affine)) _ id x d ⟨γ, ⟨⟩⟩ _).trans ?_
  erw [show ((zicclsmBytecodeDraw adm bitsOf (PortGapsVanish adm G keyOf pubOf table.affine)).script
    x).eval d ⟨γ, ⟨⟩⟩ = ([], ⟨x, γ⟩, d) from rfl]
  dsimp only
  exact congrArg (fun r : List Choreo.VerifierCheck × _ × O.Data => ([] ++ r.1, r.2.1, r.2.2))
    (eval_zicclsmHostedPorts adm bitsOf G keyOf pubOf E table hT x d γ c β rounds z e)

/-- **The verifier's checks with a family**, in transcript order: the mask-2 halt check
`"public halt"`; then, on `γ` and the port draw `c`, which the verifier draws and checks
nothing about, the round checks of the `max(b, M + 1)` rounds from
`σ = β_bc · c_in + Σ_m β_m · v_m` (`zicclsmHostedClaim`), which give the batch point `r` and
the final value `v'`; then

`"terminal"`: `v' = zicclsmHostedTerminalValue`, the native term on the last `b` coordinates of
`r` plus the port members' terminals on the last `M + 1`, each times its idle factor.

It outputs `z_bc` at the native point `a_bc` with `γ`, and the endpoints: the earlier points,
`c`, the port point `ρ` and the endpoint values `e`. The round checks pass on every transcript,
so the halt check and the terminal check are the tests.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:179-240` fuses the port members into
the batch, and `crates/binary-jolt-verifier/src/stages/engine.rs::verify` (lines 740-796) makes
the terminal check. -/
theorem eval_memoryBytecodeZicclsmHosted (x : ZicclsmBytecodeInput adm × PortIn) (d : O.Data)
    (γ : ZicclsmBytecodeTerm adm → F128) (c : PortsDraw adm.occupancy counts)
    (β : (zicclsmHostedBatch adm bitsOf G keyOf pubOf E table hT).Member → F128)
    (rounds : OracleTranscript (zicclsmHostedBatch adm bitsOf G keyOf pubOf E table hT).roundsSpec)
    (z : F128) (e : (s : OccupiedSlot adm.occupancy) → E.Sent s → F128) :
    ((memoryBytecodeZicclsmHostedStage adm bitsOf G keyOf pubOf E table hT).script x).eval d
        (zicclsmHostedTranscript adm bitsOf G keyOf pubOf E table hT γ c β rounds (z, e)) =
      let B := zicclsmHostedBatch adm bitsOf G keyOf pubOf E table hT
      let σ := zicclsmHostedClaim adm bitsOf G keyOf pubOf E table hT x γ c β
      let tr := B.decode σ rounds
      let r := B.point tr
      (⟨"public halt", zicclsmHaltCheck adm⟩ :: (B.roundChecks σ tr ++
          [⟨"terminal", decide (B.finalValue σ tr =
            zicclsmHostedTerminalValue adm bitsOf G keyOf pubOf E table hT x γ c β r z e)⟩]),
        (⟨x.1, γ, (MemberWindow.last adm.layout.logKBytecode
          (le_max_left _ (adm.occupancy.M + 1))).point r, z⟩,
          ⟨keyOf x.2, c, (MemberWindow.last (adm.occupancy.M + 1)
            (le_max_right adm.layout.logKBytecode _)).point r, e⟩), d) := by
  refine (eval_zicclsmHaltCheck_seq adm bitsOf (PortGapsVanish adm G keyOf pubOf table.affine) _ x d
    _).trans ?_
  exact congrArg (fun r : List Choreo.VerifierCheck × _ × O.Data =>
    (⟨"public halt", zicclsmHaltCheck adm⟩ :: r.1, r.2))
    (eval_zicclsmHostedAddress adm bitsOf G keyOf pubOf E table hT x d γ c β rounds z e)

/-! ## The checks of the stage by occupancy -/

/-- **A transcript of a stage, read as a transcript of an equal stage**: along `h : S = S'`, a
transcript of `S'` is one of `S`. The stage by occupancy is a branch of an `if`, so its messages
are those of the branch that the occupancy picks. -/
def Stage.castTranscript {In Out : Type} {S S' : Stage O In Out} (h : S = S')
    (tr : OracleTranscript S'.spec) : OracleTranscript S.spec :=
  h ▸ tr

/-- **Equal stages make the same checks** on a transcript and its cast. -/
theorem Stage.eval_castTranscript {In Out : Type} {S S' : Stage O In Out} (h : S = S') (x : In)
    (d : O.Data) (tr : OracleTranscript S'.spec) :
    (S.script x).eval d (Stage.castTranscript h tr) = (S'.script x).eval d tr := by
  subst h
  rfl

/-- **The verifier's checks of `memory.bytecode` with a straddle family**
(`adm.occupancy.any = true`): those of the stage that hosts the port members
(`eval_memoryBytecodeZicclsmHosted`), the mask-2 halt check, the round checks from
`σ = β_bc · c_in + Σ_m β_m · v_m` and the terminal check `v' = zicclsmHostedTerminalValue`.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:179-240` -/
theorem eval_memoryBytecodeZicclsmStage_of_any [Inhabited K] (h : adm.occupancy.any = true)
    (x : ZicclsmBytecodeInput adm × PortIn) (d : O.Data) (γ : ZicclsmBytecodeTerm adm → F128)
    (c : PortsDraw adm.occupancy counts)
    (β : (zicclsmHostedBatch adm bitsOf G keyOf pubOf E table hT).Member → F128)
    (rounds : OracleTranscript (zicclsmHostedBatch adm bitsOf G keyOf pubOf E table hT).roundsSpec)
    (z : F128) (e : (s : OccupiedSlot adm.occupancy) → E.Sent s → F128) :
    ((memoryBytecodeZicclsmStage adm bitsOf G keyOf pubOf E table hT).script x).eval d
        (Stage.castTranscript
          (memoryBytecodeZicclsmStage_of_any adm bitsOf G keyOf pubOf E table hT h)
          (zicclsmHostedTranscript adm bitsOf G keyOf pubOf E table hT γ c β rounds (z, e))) =
      let B := zicclsmHostedBatch adm bitsOf G keyOf pubOf E table hT
      let σ := zicclsmHostedClaim adm bitsOf G keyOf pubOf E table hT x γ c β
      let tr := B.decode σ rounds
      let r := B.point tr
      (⟨"public halt", zicclsmHaltCheck adm⟩ :: (B.roundChecks σ tr ++
          [⟨"terminal", decide (B.finalValue σ tr =
            zicclsmHostedTerminalValue adm bitsOf G keyOf pubOf E table hT x γ c β r z e)⟩]),
        (⟨x.1, γ, (MemberWindow.last adm.layout.logKBytecode
          (le_max_left _ (adm.occupancy.M + 1))).point r, z⟩,
          ⟨keyOf x.2, c, (MemberWindow.last (adm.occupancy.M + 1)
            (le_max_right adm.layout.logKBytecode _)).point r, e⟩), d) :=
  (Stage.eval_castTranscript _ x d _).trans
    (eval_memoryBytecodeZicclsmHosted adm bitsOf G keyOf pubOf E table hT x d γ c β rounds z e)

/-- **The verifier's checks of `memory.bytecode` with no straddle family**
(`adm.occupancy.any = false`): those of the plain stage (`eval_memoryBytecodeZicclsmPlain`), the
mask-2 halt check, the round checks from `σ = β · c_in` and the terminal check
`v' = β · (z_bc + γ_κ · eq(f, a_bc) · Σ_y col_y(a_bc))`; it reports no endpoint values.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::check_public_halt`
(lines 325-349) and `native_terminal` (lines 1046-1062) -/
theorem eval_memoryBytecodeZicclsmStage_of_any_eq_false [Inhabited K]
    (h : adm.occupancy.any = false) (x : ZicclsmBytecodeInput adm × PortIn) (d : O.Data)
    (γ : ZicclsmBytecodeTerm adm → F128) (β : Unit → F128)
    (rounds : OracleTranscript (zicclsmPlainBatch adm bitsOf (PortIn := PortIn) (counts := counts) K
      E.Sent).roundsSpec)
    (z : F128) :
    ((memoryBytecodeZicclsmStage adm bitsOf G keyOf pubOf E table hT).script x).eval d
        (Stage.castTranscript
          (memoryBytecodeZicclsmStage_of_any_eq_false adm bitsOf G keyOf pubOf E table hT h)
          (zicclsmPlainTranscript adm bitsOf K E.Sent γ β rounds z)) =
      let B := zicclsmPlainBatch adm bitsOf (PortIn := PortIn) (counts := counts) K E.Sent
      let σ := β () * ZicclsmBytecode.inputClaim x.1 γ
      let tr := B.decode σ rounds
      let a : Fin adm.layout.logKBytecode → F128 := B.point tr
      (⟨"public halt", zicclsmHaltCheck adm⟩ :: (B.roundChecks σ tr ++
          [⟨"terminal", decide (B.finalValue σ tr = β () * (z + γ (.inl .kappa) *
            ZicclsmBytecode.eqFinalAt a * ZicclsmBytecode.variantColumnSum a))⟩]),
        (⟨x.1, γ, a, z⟩, ZicclsmBytecode.noEndpoints), d) :=
  (Stage.eval_castTranscript _ x d _).trans
    (eval_memoryBytecodeZicclsmPlain adm bitsOf K E.Sent x d γ β rounds z)

end BinaryJoltQed.Piop.Stages
