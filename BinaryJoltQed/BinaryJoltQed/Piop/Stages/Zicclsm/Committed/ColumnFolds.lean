import BinaryJoltQed.Piop.Stages.Memory.Bytecode.ColumnFolds
import BinaryJoltQed.Piop.Stages.Zicclsm.Committed.Bytecode

/-!
# The mask-2 folds from the bytecode columns are the true folds

The verifier of committed mask-2 `memory.bytecode` computes the five folds `h_e` from the 256
columns that the prover sends (`foldsFromColumnsZicclsm`). This file shows that on the true
columns of the honest key (`StaticEncodesZicclsm`) these are the folds `ZicclsmBytecode.fold` of
the public mask-2 stage (`foldsFromColumnsZicclsm_eq_fold`).

Each field that an RV64I term reads is a configured linear reading of the packed mask-2 lanes
(`Protocol.SheetReading.Configured`), so its extension at `a_bc` is the reading of the columns at
`a_bc`; on a row that `Configured.RowsEncoded` admits the reading is the field
(`Configured.sheetReading_imm` and the like, which hold for every configuration). The straddle
code of a row is `∑_q code(q) Variant_q`, linear in the variant lanes. The PC and the
fall-through PC come from the carry recurrence (`Exec.pcLift_eq`). The linearity lemmas restate,
for the configured readers, the private ones of `Memory/Bytecode/ColumnFolds.lean`.

## Main statements

* `ZicclsmAdmitted.pub_pcBase`, `ZicclsmAdmitted.pub_final`: the base and final PC of the rows.
* `ZicclsmAdmitted.finalRow_committedMeta`, `ZicclsmAdmitted.eqFinalAt_committedMeta`: the final
  row of the rows is the final row of the metadata.
* `foldsFromColumnsZicclsm_eq_fold`: on the true columns the folds are `ZicclsmBytecode.fold`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open BinaryJoltQed.Protocol
open BinaryJoltQed.Protocol.EvalContext (mleAt slice)
open BinaryJoltQed.Protocol.Tables (BytecodeGroup ofBool)
open BinaryJoltQed.Bytecode (Configuration)
open BinaryJoltQed.Verifier.Transcript (F128)

/-! ### Linearity of the configured sheet readings -/

section Linearity

variable {b : ℕ} (u : Fin b → F128) (row : Fin (2 ^ b) → Fin 256 → F128) (cfg : Configuration)

private theorem mle_ite (p : Prop) [Decidable p] (f g : Fin (2 ^ b) → F128) :
    mleAt u (fun k => if p then f k else g k) = if p then mleAt u f else mleAt u g := by
  by_cases h : p
  · simp only [ite_eq_left h]
  · simp only [ite_eq_right h]

private theorem mle_lane (j : ℕ) :
    mleAt u (fun k => SheetReading.lane (row k) j) =
      SheetReading.lane (fun y => mleAt u fun k => row k y) j := by
  by_cases h : j < 256
  · simp only [SheetReading.lane, h, ↓reduceDIte]
  · simp only [SheetReading.lane, h, ↓reduceDIte, mleAt_const]

private theorem mle_valid :
    mleAt u (fun k => SheetReading.Configured.valid cfg (row k)) =
      SheetReading.Configured.valid cfg (fun y => mleAt u fun k => row k y) := by
  simp only [SheetReading.Configured.valid, mleAt_sum, mle_lane]

private theorem mle_variant (q : Fin (2 ^ 6)) :
    mleAt u (fun k => SheetReading.Configured.variant cfg (row k) q) =
      SheetReading.Configured.variant cfg (fun y => mleAt u fun k => row k y) q := by
  simp only [SheetReading.Configured.variant, mle_ite, mle_lane, mleAt_const]

private theorem mle_flag (p : Bytecode.Variant → Bool) :
    mleAt u (fun k => SheetReading.Configured.flag cfg p (row k)) =
      SheetReading.Configured.flag cfg p (fun y => mleAt u fun k => row k y) := by
  simp only [SheetReading.Configured.flag, mleAt_sum, mle_ite, mle_lane, mleAt_const]

private theorem mle_kind (digit : Bytecode.Variant → Option ℕ) (j : ℕ) :
    mleAt u (fun k => SheetReading.Configured.kind cfg digit (row k) j) =
      SheetReading.Configured.kind cfg digit (fun y => mleAt u fun k => row k y) j := by
  simp only [SheetReading.Configured.kind, mleAt_sum, mle_ite, mle_lane, mleAt_const]

private theorem mle_register (start : ℕ) (j : Fin (2 ^ 5)) :
    mleAt u (fun k => SheetReading.Configured.register cfg start (row k) j) =
      SheetReading.Configured.register cfg start (fun y => mleAt u fun k => row k y) j := by
  simp only [SheetReading.Configured.register, mle_ite, mleAt_add, mle_valid, mleAt_sum,
    mle_lane]

private theorem mle_imm (lowest : BitVec 64) (j : Fin 64) :
    mleAt u (fun k => SheetReading.Configured.imm cfg lowest (row k) j) =
      SheetReading.Configured.imm cfg lowest (fun y => mleAt u fun k => row k y) j := by
  simp only [SheetReading.Configured.imm, mle_ite, mleAt_add, mleAt_const_mul, mle_flag,
    mle_lane]

private theorem mle_pcImm (base : BitVec 64) (j : Fin 64) :
    mleAt u (fun k => SheetReading.Configured.pcImm cfg base (row k) j) =
      SheetReading.Configured.pcImm cfg base (fun y => mleAt u fun k => row k y) j := by
  simp only [SheetReading.Configured.pcImm, mle_ite, mleAt_add, mleAt_const_mul, mle_valid,
    mleAt_sum, mle_lane]

end Linearity

/-- **A weighted linear reading of the columns at `a` is the extension of the weighted field**:
when the reading `R` commutes with the extension and reads the field `f` on each row. -/
private theorem weightedReading_mle {b n : ℕ} (a : Fin b → F128)
    (row : Fin (2 ^ b) → Fin 256 → F128) (w : Fin n → F128)
    (R : (Fin 256 → F128) → Fin n → F128) (f : Fin (2 ^ b) → Fin n → Bool)
    (comm : ∀ j, mleAt a (fun k => R (row k) j) = R (fun y => mleAt a fun k => row k y) j)
    (hf : ∀ k j, R (row k) j = ofBool (f k j)) :
    weightedReading w (R fun y => mleAt a fun k => row k y) =
      mleAt a (fun k => ∑ j, w j * ofBool (f k j)) := by
  rw [mleAt_sum, weightedReading]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [mleAt_const_mul, ← comm j]
  exact congrArg (w j * ·) (congrArg (mleAt a) (funext fun k => hf k j))

/-- The fall-through PC of row `k` is the PC from the base `pc_base + 4`. -/
private theorem ft_add (base : BitVec 64) (k : ℕ) :
    base + 4#64 + BitVec.ofNat 64 (4 * k) = base + BitVec.ofNat 64 (4 * k) + 4#64 := by
  rw [BitVec.add_assoc, BitVec.add_assoc, BitVec.add_comm (4#64)]

/-- A sum over the RV64I terms, written out in their order. -/
private theorem sum_bytecodeTerm (f : BytecodeTerm → F128) :
    ∑ t, f t = f .imm + (f .fallThroughPC + (f .pcPlusImm + (f .pc + (f .variant +
      (f .shiftKind + (f .accessKind + (f .keyKind + (f .branch + (f .rs1Ra + (f .rs2Ra +
      (f .rdWaRead + (f .rdWaWrite + (f .store + (f .entry + (f .next + f .kappa)))))))))))))))
      := by
  rw [show (Finset.univ : Finset BytecodeTerm) = {.imm, .fallThroughPC, .pcPlusImm, .pc, .variant,
    .shiftKind, .accessKind, .keyKind, .branch, .rs1Ra, .rs2Ra, .rdWaRead, .rdWaWrite, .store,
    .entry, .next, .kappa} from rfl]
  repeat rw [Finset.sum_insert (by decide)]
  rw [Finset.sum_singleton]

/-! ### The base and the final row -/

namespace ZicclsmAdmitted

variable (adm : ZicclsmAdmitted)

/-- **The PC of row 0 of the admitted rows is the program's `pc_base`**: the rows are the
statement's (`pub_eq`). -/
theorem pub_pcBase : adm.pub.pcBase = adm.statement.program.pcBase.toBitVec := by
  rw [adm.pub_eq]
  rfl

/-- **The final PC of the admitted rows is the header's.** -/
theorem pub_final : adm.pub.final = adm.header.finalPc.toBitVec := by
  rw [adm.pub_eq]
  rfl

/-- **The final row of the admitted rows is the final row of the metadata**: the final PC
passed `check_final_pc` (`ZicclsmAdmitted.finalChecked`). -/
theorem finalRow_committedMeta :
    adm.pub.finalRow = some adm.committedMeta.finalRow := by
  have h := adm.committedChecks.finalChecked
  rw [adm.pub_eq]
  unfold Tables.PublicRows.finalRow
  exact dite_eq_left h

/-- **`eq(f, ·)` of the rows is `eq(f, ·)` of the metadata.** -/
theorem eqFinalAt_committedMeta (a : Fin adm.layout.logKBytecode → F128) :
    ZicclsmBytecode.eqFinalAt a = eqFinalMeta adm.committedMeta a := by
  simp only [ZicclsmBytecode.eqFinalAt, BytecodeView.eqFinal, finalRow_committedMeta adm]
  rfl

end ZicclsmAdmitted

/-! ### The folds from the true columns -/

variable {adm : ZicclsmAdmitted}

/-- The mask-2 fold `h_e`, written as its sum over the terms. -/
private theorem fold_eq_sum (x : ZicclsmBytecodeInput adm) (γ : ZicclsmBytecodeTerm adm → F128)
    (a : Fin adm.layout.logKBytecode → F128) (e : BytecodeGroup) :
    ZicclsmBytecode.fold x γ a e =
      ∑ t, if ZicclsmBytecode.group t = some e then γ t * mleAt a (ZicclsmBytecode.row x t)
        else 0 :=
  rfl

private theorem group_inl (t : BytecodeTerm) :
    ZicclsmBytecode.group (adm := adm) (.inl t) = BytecodeTerm.group t :=
  rfl

private theorem group_inr (q : Fin adm.occupancy.any.toNat) :
    ZicclsmBytecode.group (adm := adm) (.inr q) = some .router :=
  rfl

private theorem row_inl (x : ZicclsmBytecodeInput adm) (t : BytecodeTerm) :
    ZicclsmBytecode.row x (.inl t) = ZicclsmBytecode.nativeRow x t :=
  rfl

private theorem row_inr (x : ZicclsmBytecodeInput adm) (q : Fin adm.occupancy.any.toNat) :
    ZicclsmBytecode.row x (.inr q) = ZicclsmBytecode.straddleCode :=
  rfl

/-- **On the honest key the folds from the true columns are the public mask-2 folds**: when the
static table encodes the admitted mask-2 rows (`StaticEncodesZicclsm`), the folds that the
verifier computes from the bytecode face's columns at `a_bc` are `ZicclsmBytecode.fold x γ a_bc`,
straddle code term included. -/
theorem foldsFromColumnsZicclsm_eq_fold {O : Interactive.OracleBundle}
    {staticOf : O.Data → StaticTable adm.committedMeta.shape}
    (encodes : StaticEncodesZicclsm adm staticOf) (x : ZicclsmBytecodeInput adm)
    (γ : ZicclsmBytecodeTerm adm → F128) (aBc : Fin adm.layout.logKBytecode → F128)
    (d : O.Data) (e : BytecodeGroup) :
    foldsFromColumnsZicclsm x γ aBc (staticFaceColumns (staticOf d) .bytecode aBc) e =
      ZicclsmBytecode.fold x γ aBc e := by
  let row := Configured.sheetRow (R := F128) zicclsmConfiguration adm.lowestAddress.toBitVec
    adm.pub
  have enc := adm.encoded
  have hc : staticFaceColumns (staticOf d) .bytecode aBc = fun y => mleAt aBc fun k => row k y :=
    funext fun y => congrArg (mleAt aBc) (funext fun k => congrArg ofBool (encodes.bytecode d k y))
  have hImm : weightedReading (fun j : Fin 64 => eq (slice x.x 0 6) (bits j))
      (SheetReading.Configured.imm zicclsmConfiguration adm.lowestAddress.toBitVec
        (fun y => mleAt aBc fun k => row k y)) = mleAt aBc (ZicclsmBytecode.nativeRow x .imm) :=
    weightedReading_mle aBc row _ _ (fun k j => (adm.pub.imm k).getLsbD j.val)
      (mle_imm aBc row _ _) (Configured.sheetReading_imm _ _ _ enc)
  have hPcImm : weightedReading (fun j : Fin 64 => eq (slice x.x 0 6) (bits j))
      (SheetReading.Configured.pcImm zicclsmConfiguration adm.statement.program.pcBase.toBitVec
        (fun y => mleAt aBc fun k => row k y)) =
        mleAt aBc (ZicclsmBytecode.nativeRow x .pcPlusImm) := by
    rw [← adm.pub_pcBase]
    exact weightedReading_mle aBc row _ _ (fun k j => (adm.pub.pcImm k).getLsbD j.val)
      (mle_pcImm aBc row _ _) (Configured.sheetReading_pcImm _ _ _ enc)
  have hVariant : weightedReading (fun j => eq (slice x.x 10 6) (bits j))
      (SheetReading.Configured.variant zicclsmConfiguration
        (fun y => mleAt aBc fun k => row k y)) =
        mleAt aBc (ZicclsmBytecode.nativeRow x .variant) :=
    weightedReading_mle aBc row _ _ adm.pub.variant (mle_variant aBc row _)
      (Configured.sheetReading_variant _ _ _ enc)
  have hShift : weightedReading (n := 2 ^ 3) (fun j => eq (slice x.x 12 3) (bits j))
      (fun j => SheetReading.Configured.kind zicclsmConfiguration
        (Configured.shiftDigit zicclsmConfiguration) (fun y => mleAt aBc fun k => row k y) j.val) =
        mleAt aBc (ZicclsmBytecode.nativeRow x .shiftKind) :=
    weightedReading_mle aBc row _ (fun c j => SheetReading.Configured.kind _ _ c j.val)
      adm.pub.shiftKind (fun j => mle_kind aBc row _ _ j.val)
      (Configured.sheetReading_shiftKind _ _ _ enc)
  have hAccess : weightedReading (n := 2 ^ 4) (fun j => eq (slice x.x 11 4) (bits j))
      (fun j => SheetReading.Configured.kind zicclsmConfiguration
        (Configured.accessDigit zicclsmConfiguration) (fun y => mleAt aBc fun k => row k y)
          j.val) =
        mleAt aBc (ZicclsmBytecode.nativeRow x .accessKind) :=
    weightedReading_mle aBc row _ (fun c j => SheetReading.Configured.kind _ _ c j.val)
      adm.pub.accessKind (fun j => mle_kind aBc row _ _ j.val)
      (Configured.sheetReading_accessKind _ _ _ enc)
  have hKey : weightedReading (n := 2 ^ 3) (fun j => eq (slice x.x 14 3) (bits j))
      (fun j => SheetReading.Configured.kind zicclsmConfiguration
        (Configured.keyDigit zicclsmConfiguration) (fun y => mleAt aBc fun k => row k y) j.val) =
        mleAt aBc (ZicclsmBytecode.nativeRow x .keyKind) :=
    weightedReading_mle aBc row _ (fun c j => SheetReading.Configured.kind _ _ c j.val)
      adm.pub.keyKind (fun j => mle_kind aBc row _ _ j.val)
      (Configured.sheetReading_keyKind _ _ _ enc)
  have hReg (start : ℕ) (f : Fin (2 ^ adm.layout.logKBytecode) → Fin (2 ^ 5) → Bool)
      (hf : ∀ k j, SheetReading.Configured.register zicclsmConfiguration start (row k) j =
        ofBool (f k j)) :
      weightedReading (fun j => eq (ZicclsmBytecode.registerPoint x.aRam) (bits j))
        (SheetReading.Configured.register zicclsmConfiguration start
          (fun y => mleAt aBc fun k => row k y)) =
        mleAt aBc (fun k => mleAt (ZicclsmBytecode.registerPoint x.aRam) fun u =>
          ofBool (f k u)) :=
    weightedReading_mle aBc row _ _ f (mle_register aBc row _ start) hf
  have hBranch : SheetReading.Configured.flag zicclsmConfiguration
      (Configured.isBranch zicclsmConfiguration) (fun y => mleAt aBc fun k => row k y) =
      mleAt aBc (ZicclsmBytecode.nativeRow x .branch) := by
    rw [← mle_flag aBc row]
    exact congrArg (mleAt aBc) (funext (Configured.sheetReading_branch _ _ _ enc))
  have hStore : SheetReading.Configured.flag zicclsmConfiguration
      (Configured.isStore zicclsmConfiguration) (fun y => mleAt aBc fun k => row k y) =
      mleAt aBc (ZicclsmBytecode.nativeRow x .store) := by
    rw [← mle_flag aBc row]
    exact congrArg (mleAt aBc) (funext (Configured.sheetReading_store _ _ _ enc))
  have hPc : Exec.pcLift (fun j => eq (slice x.x 0 6) (bits j))
      (Array.ofFn (n := adm.layout.logKBytecode) aBc)
      adm.statement.program.pcBase.toBitVec = mleAt aBc (ZicclsmBytecode.nativeRow x .pc) := by
    rw [← adm.pub_pcBase]
    exact Exec.pcLift_eq _ aBc adm.pub.pcBase
  have hFt : Exec.pcLift (fun j => eq (slice x.x 0 6) (bits j))
      (Array.ofFn (n := adm.layout.logKBytecode) aBc)
      (adm.statement.program.pcBase.toBitVec + 4#64) =
        mleAt aBc (ZicclsmBytecode.nativeRow x .fallThroughPC) := by
    rw [← adm.pub_pcBase, Exec.pcLift_eq]
    simp only [ZicclsmBytecode.nativeRow, ft_add, ofBool]
    rfl
  have hVar (q : Fin (2 ^ 6)) : SheetReading.Configured.variant zicclsmConfiguration
      (fun y => mleAt aBc fun k => row k y) q =
        mleAt aBc fun k => ofBool (adm.pub.variant k q) := by
    rw [← mle_variant aBc row]
    exact congrArg (mleAt aBc) (funext fun k => Configured.sheetReading_variant _ _ _ enc k q)
  have hCode : ∑ q : Fin (2 ^ 6), ZicclsmBytecode.variantCode q *
      SheetReading.Configured.variant zicclsmConfiguration
        (fun y => mleAt aBc fun k => row k y) q = mleAt aBc ZicclsmBytecode.straddleCode := by
    rw [show ZicclsmBytecode.straddleCode (adm := adm) = fun k => ∑ q : Fin (2 ^ 6),
      ofBool (adm.pub.variant k q) * ZicclsmBytecode.variantCode q from rfl, mleAt_sum]
    refine Finset.sum_congr rfl fun q _ => ?_
    rw [hVar, mleAt_mul_const, mul_comm]
  have hRs1 : _ = mleAt aBc (ZicclsmBytecode.nativeRow x .rs1Ra) :=
    hReg _ _ (Configured.sheetReading_rs1Ra _ _ _ enc)
  have hRs2 : _ = mleAt aBc (ZicclsmBytecode.nativeRow x .rs2Ra) :=
    hReg _ _ (Configured.sheetReading_rs2Ra _ _ _ enc)
  have hRd : _ = mleAt aBc (ZicclsmBytecode.nativeRow x .rdWaRead) :=
    hReg _ _ (Configured.sheetReading_rdWa _ _ _ enc)
  have hRd' : _ = mleAt aBc (ZicclsmBytecode.nativeRow x .rdWaWrite) := hRd
  have hEntry : _ = mleAt aBc (ZicclsmBytecode.nativeRow x .entry) := hPc
  have hNext : _ = mleAt aBc (ZicclsmBytecode.nativeRow x .next) := hPc
  rw [hc]
  cases e <;> rw [fold_eq_sum, Fintype.sum_sum_type, sum_bytecodeTerm] <;>
    simp only [group_inl, group_inr, row_inl, row_inr,
      BytecodeTerm.group, Option.some.injEq, reduceCtorEq, ↓reduceIte, add_zero,
      zero_add, Finset.sum_const_zero] <;> dsimp only [foldsFromColumnsZicclsm]
  case router =>
    rw [hImm, hPcImm, hVariant, hShift, hAccess, hKey, hBranch, hPc, hFt, hCode]
    ring
  case read => rw [hRs1, hRs2, hRd, add_assoc]
  case value => rw [hRd', hStore]
  case entry => rw [hEntry]
  case next => rw [hNext]

end BinaryJoltQed.Piop.Stages
