import BinaryJoltQed.Piop.Stages.Memory.Bytecode.Halt
import BinaryJoltQed.Piop.Stages.TableEval
import BinaryJoltQed.Piop.Stages.Zicclsm.Committed.ColumnFolds

/-!
# The halt term of committed mask-2 `memory.bytecode`

With a committed `RV64I_Zicclsm` program the membership term of `memory.bytecode` tests the halt
through the linear form `H` of the 256 bytecode columns (`committedHaltTerm`), as for RV64I.
`H` reads the halt variant's selector lane, the 32 low immediate lanes and the `rs1` and `rs2`
lanes, all below lane 170. Under mask 2 these lanes are the RV64I lanes: the variant count is 45
and the selector of `SUCCESS` and `EBREAK` is the RV64I one, since a dense selector depends only
on `adv()` (`crates/binary-jolt-arith/src/configuration.rs:122-129`, `Configuration::selector`),
which mask 2 leaves unset. Mask 2 changes only lanes that depend on the access test of a row
(`sign_nonmem`, `mem_upper_wrap`), which `H` does not read.

So on the encoded mask-2 rows `H = 1` exactly when the row halts, and at the final row this is
`Constraints.Run.FinalRowHalts` at `zicclsmConfiguration`. On the honest key the claim `H(T_f) = 1`
of `κ` is therefore the claimed halt, and the other input claims are those of the public mask-2
stage (`zicclsmCommittedInputHolds_iff`).

## Main statements

* `zicclsm_packedSheet_eq_of_lt`: below lane 170 the mask-2 packed sheet is the RV64I sheet.
* `committedHaltTerm_zicclsmSheetRow_eq_one_iff`: on an encoded mask-2 row, `H = 1` exactly when
  the row is valid, selects the halt variant, has a zero low immediate word and equal source
  register names.
* `zicclsmCommittedHaltTerm_eq_one_iff_halts`: at the final row of an admitted mask-2 program,
  `H = 1` exactly when `FinalRowHalts` holds at `zicclsmConfiguration`.
* `zicclsmCommittedInputHolds_iff`: on the honest key the input claims of the committed mask-2
  stage are the public mask-2 claims other than `κ`, together with `FinalRowHalts`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open BinaryJoltQed.Protocol
open BinaryJoltQed.Protocol.EvalContext (mleAt)
open BinaryJoltQed.Protocol.Tables (PublicRows ofBool)
open BinaryJoltQed.Bytecode (Configuration)
open BinaryJoltQed.Verifier.Transcript (F128)

/-! ## The lanes of the halt term under mask 2 -/

/-- Mask 2 has the RV64I dense variants: the variant list depends only on `adv`. -/
theorem zicclsm_variants : zicclsmConfiguration.variants = Configuration.rv64i.variants :=
  Configuration.variants_congr rfl

section Rows

variable {a b : ℕ} (lowestAddress : BitVec 64) (pub : PublicRows a b)

/-- **Below lane 170 the mask-2 packed sheet is the RV64I sheet**: both have 45 variant lanes,
followed by the register lanes and the low immediate word at the same offsets. -/
theorem zicclsm_packedSheet_eq_of_lt (k : Fin (2 ^ b)) (y : Fin 256) (hy : y.val < 170) :
    Configured.packedSheet zicclsmConfiguration lowestAddress pub k y =
      packedSheet lowestAddress pub k y := by
  unfold packedSheet Configured.packedSheet
  simp only [show Configured.variantCount zicclsmConfiguration = 45 from rfl, variantCount_rv64i,
    Nat.reduceAdd, Nat.reduceSub]
  split_ifs <;> first | omega | simp only [*, ↓reduceDIte, ↓reduceIte]

/-- **The halt term reads only lanes below 170**: two column vectors that agree there have the
same halt term. -/
theorem committedHaltTerm_congr (panic : Bool) {c c' : Fin 256 → F128}
    (h : ∀ y : Fin 256, y.val < 170 → c y = c' y) :
    committedHaltTerm panic c = committedHaltTerm panic c' := by
  unfold committedHaltTerm
  refine congrArg₂ (· + ·) (congrArg₂ (· + ·) (congrArg₂ (· + ·) (h _ ?_) ?_) ?_) ?_
  · show haltSelector panic < 170
    have := haltSelector_lt panic
    omega
  · exact Finset.sum_congr rfl fun i _ => by
      rw [h ⟨138 + i.val, by omega⟩ (by show 138 + i.val < 170; omega)]
  · exact Finset.sum_congr rfl fun i _ => by
      rw [h ⟨45 + i.val, by omega⟩ (by show 45 + i.val < 170; omega)]
  · exact Finset.sum_congr rfl fun i _ => by
      rw [h ⟨76 + i.val, by omega⟩ (by show 76 + i.val < 170; omega)]

/-- **On an encoded mask-2 row the halt term is one exactly when the row halts**: the row is
valid, selects the halt variant that `panic` claims, has zero low 32 immediate bits, and its two
source register indicators have equal name XORs. It is `committedHaltTerm_sheetRow_eq_one_iff`
read on the RV64I lanes, which the mask-2 sheet shares below lane 170. -/
theorem committedHaltTerm_zicclsmSheetRow_eq_one_iff
    (h : Configured.RowsEncoded zicclsmConfiguration lowestAddress pub) (panic : Bool)
    (k : Fin (2 ^ b)) :
    committedHaltTerm panic (Configured.sheetRow zicclsmConfiguration lowestAddress pub k) = 1 ↔
      pub.valid k = true ∧
        pub.variant k ⟨haltSelector panic, by have := haltSelector_lt panic; omega⟩ = true ∧
        (pub.imm k).setWidth 32 = 0#32 ∧ registerXor (pub.rs1Ra k) = registerXor (pub.rs2Ra k) := by
  rw [committedHaltTerm_congr panic (c' := sheetRow lowestAddress pub k)
    fun y hy => congrArg ofBool (zicclsm_packedSheet_eq_of_lt lowestAddress pub k y hy)]
  cases hv : pub.valid k
  · have zero (y : Fin 256) : sheetRow (R := F128) lowestAddress pub k y = 0 := by
      simp only [sheetRow, packedSheet_eq, hv, Bool.false_and]
      rfl
    simp only [zero, committedHaltTerm, zero_mul, Finset.sum_const_zero, add_zero, zero_ne_one,
      Bool.false_eq_true, false_and]
  · obtain ⟨q, -, -, hq, -⟩ := h.kinds k hv
    obtain ⟨r₁, r₂, -, h₁, h₂, -⟩ := h.registers k hv
    rw [committedHaltTerm_validRow lowestAddress pub panic hv hq h₁ h₂, haltWord_eq_one_iff,
      funext h₁, funext h₂, registerXor_indicator, registerXor_indicator, hq]
    simp only [decide_eq_true_eq, true_and]
    refine and_congr Iff.rfl (and_congr Iff.rfl ⟨fun e => e ▸ rfl, fun e => Fin.ext ?_⟩)
    have := congrArg BitVec.toNat e
    simpa only [BitVec.toNat_ofNat, Nat.mod_eq_of_lt r₁.isLt, Nat.mod_eq_of_lt r₂.isLt] using this

end Rows

/-! ## The final row of an admitted program -/

/-- **The halt term of the final mask-2 row is one exactly when the final row halts**
(`Constraints.Run.FinalRowHalts` at `zicclsmConfiguration`), for an admitted mask-2 program
whose final PC indexes row `f`. The admitted rows are encoded under mask 2
(`ZicclsmAdmitted.encoded`) and their PC range fits (`ZicclsmAdmitted.pcRange`); the halt
variant sits at the RV64I selector in the mask-2 variant list (`zicclsm_variants`). -/
theorem zicclsmCommittedHaltTerm_eq_one_iff_halts (adm : ZicclsmAdmitted)
    {f : Fin (2 ^ adm.layout.logKBytecode)} (hf : adm.pub.finalRow = some f) :
    committedHaltTerm adm.statement.panic
        (Configured.sheetRow zicclsmConfiguration adm.lowestAddress.toBitVec adm.pub f) = 1 ↔
      Constraints.Run.FinalRowHalts zicclsmConfiguration adm.widths adm.pub
        adm.statement.panic := by
  rw [committedHaltTerm_zicclsmSheetRow_eq_one_iff _ _ adm.encoded]
  constructor
  · rintro ⟨hv, hs, hi, hr⟩
    exact ⟨adm.pcRange, f, hf, hv,
      ⟨_, hs, zicclsm_variants ▸ rv64i_variants_haltSelector _⟩, hi, hr⟩
  · rintro ⟨-, f', hf', hv, ⟨q', hq', hvar⟩, hi, hr⟩
    obtain rfl : f' = f := Option.some.inj (hf'.symm.trans hf)
    refine ⟨hv, ?_, hi, hr⟩
    obtain ⟨q, -, -, hq, -⟩ := adm.encoded.kinds f' hv
    have e₁ : q' = q := of_decide_eq_true ((hq q').symm.trans hq')
    have e₂ : q'.val = haltSelector adm.statement.panic :=
      eq_haltSelector_of_variants (zicclsm_variants ▸ hvar)
    rw [hq, decide_eq_true_eq, ← e₁]
    exact Fin.ext e₂.symm

/-! ## The input claims on the honest key -/

namespace ZicclsmCommittedBytecode

variable {adm : ZicclsmAdmitted}

/-- Only the membership term has no cycle-weight group. -/
theorem eq_kappa_of_group_eq_none {t : ZicclsmBytecodeTerm adm}
    (h : ZicclsmBytecode.group t = none) : t = .inl .kappa := by
  rcases t with t | s
  · cases t <;> simp only [ZicclsmBytecode.group_inl, BytecodeTerm.group, reduceCtorEq] at h ⊢
  · simp only [ZicclsmBytecode.group_inr, reduceCtorEq] at h

/-- **The true value of `κ` is the halt row at the final row** `f` of the metadata: the row
function of `κ` is `eq(f, ·)`. -/
theorem trueValue_kappa (x : ZicclsmBytecodeInput adm) (w : adm.layout.BitTable)
    (tbl : StaticTable adm.committedMeta.shape) :
    trueValue x w tbl (.inl .kappa) = haltRow tbl adm.committedMeta.finalRow := by
  have row : ZicclsmBytecode.row x (.inl .kappa) =
      fun k => eq (bits adm.committedMeta.finalRow) (bits k) := by
    funext k
    rw [ZicclsmBytecode.row_inl, ZicclsmBytecode.nativeRow_kappa]
    simp only [ZicclsmBytecode.eqFinalAt, BytecodeView.eqFinal, adm.finalRow_committedMeta]
    rfl
  rw [trueValue, row, ← mleAt_bits adm.committedMeta.finalRow (haltRow tbl)]
  rfl

end ZicclsmCommittedBytecode

open ZicclsmCommittedBytecode (eq_kappa_of_group_eq_none trueValue_kappa)

variable {adm : ZicclsmAdmitted} {O : Interactive.OracleBundle}
  {bitsOf : O.Data → adm.layout.BitTable} {staticOf : O.Data → StaticTable adm.committedMeta.shape}

/-- **On the honest key the input claims are the public mask-2 claims other than `κ`, and the
halt**: the claims of the other terms read the same tables as in the public mask-2 stage, and the
claim `H(T_f) = 1` of `κ` is `FinalRowHalts` at `zicclsmConfiguration`
(`zicclsmCommittedHaltTerm_eq_one_iff_halts`). -/
theorem zicclsmCommittedInputHolds_iff (encodes : StaticEncodesZicclsm adm staticOf)
    (x : ZicclsmBytecodeInput adm) (d : O.Data) :
    ZicclsmCommittedBytecode.InputHolds x (bitsOf d) (staticOf d) ↔
      (∀ t, t ≠ .inl .kappa →
          ZicclsmBytecode.claimed x t = ZicclsmBytecode.trueValue x (bitsOf d) t) ∧
        Constraints.Run.FinalRowHalts zicclsmConfiguration adm.widths adm.pub
          adm.statement.panic := by
  have other (t : ZicclsmBytecodeTerm adm) (ht : t ≠ .inl .kappa) :
      ZicclsmCommittedBytecode.trueValue x (bitsOf d) (staticOf d) t =
        ZicclsmBytecode.trueValue x (bitsOf d) t := by
    cases he : ZicclsmBytecode.group t with
    | none => exact absurd (eq_kappa_of_group_eq_none he) ht
    | some e =>
      have he' : BytecodeView.group t = some e := he
      simp only [ZicclsmCommittedBytecode.trueValue, ZicclsmBytecode.trueValue,
        BytecodeView.trueValue, ZicclsmCommittedBytecode.table, BytecodeView.table, he, he']
      rfl
  have halt : ZicclsmCommittedBytecode.trueValue x (bitsOf d) (staticOf d) (.inl .kappa) =
      committedHaltTerm adm.statement.panic
        (Configured.sheetRow zicclsmConfiguration adm.lowestAddress.toBitVec adm.pub
          adm.committedMeta.finalRow) := by
    rw [trueValue_kappa]
    unfold ZicclsmCommittedBytecode.haltRow
    exact congrArg _ (funext fun c => congrArg ofBool (encodes.bytecode d _ c))
  have iff := zicclsmCommittedHaltTerm_eq_one_iff_halts adm (adm.finalRow_committedMeta)
  constructor
  · intro h
    refine ⟨fun t ht => (h t).trans (other t ht), ?_⟩
    rw [← iff, ← halt]
    exact (h (.inl .kappa)).symm
  · rintro ⟨h, halts⟩ t
    by_cases ht : t = .inl .kappa
    · subst ht
      rw [halt, iff.mpr halts]
      rfl
    · exact (h t ht).trans (other t ht).symm

end BinaryJoltQed.Piop.Stages
