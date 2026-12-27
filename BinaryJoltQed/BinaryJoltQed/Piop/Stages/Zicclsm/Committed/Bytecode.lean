import BinaryJoltQed.Piop.Stages.Memory.Bytecode.Committed
import BinaryJoltQed.Piop.Stages.Zicclsm.Bytecode

/-!
# `memory.bytecode` for a committed `RV64I_Zicclsm` program

With a committed program the verifier reads no bytecode row. The mask-2 stage then differs from
the public mask-2 stage (`Zicclsm/Bytecode.lean`) as the committed RV64I stage
(`Memory/Bytecode/Committed.lean`) differs from the public RV64I stage:

* there is no halt check (`check_public_halt` returns at once when the view has no rows,
  `crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs:325-349`); the membership
  term has the halt table `H(T_k)` of the static rows (`ZicclsmCommittedBytecode.haltRow`);
* the prover sends, besides `z_bc`, the 256 static bytecode columns `c` at `a_bc`, and the
  terminal check reads the halt term of `c`, `v' = β (z_bc + γ_κ eq(f, a_bc) H(c))`;
* the verifier computes the folds `h_e` from the sent columns (`foldsFromColumnsZicclsm`), and
  the stage ends with the draw of the column point `ρ_col` of `Face::Bytecode`, which turns the
  sent columns into a face claim of the static table.

The halt term `committedHaltTerm` is the RV64I one: Rust's dense selector positions depend only
on `adv()` (`crates/binary-jolt-arith/src/configuration.rs:122-129`), which is false under mask
2, so `SUCCESS` and `EBREAK` keep positions 44 and 37, and the variant count is 45 for both
(`crates/binary-jolt-arith/src/configuration.rs:157-159`).

The folds read the packed mask-2 sheet (`Configured.packedSheet` at `zicclsmConfiguration`) with
the configured readers of `Protocol.SheetReading`, and, when a straddle family is declared, the
router fold adds `ĉ ∑_q code(q) Variant_q(c)`: Rust adds `ĉ · tag_lift(code)` to the router weight
of each straddling variant (`crates/binary-jolt-verifier/src/public/bytecode.rs:463-470`), and
`fold_columns_in` multiplies each variant weight by its column (lines 664-674 of the same file).

With a family the port draw and the port members are those of the public mask-2 stage
(`zicclsmPortsDraw`, `straddlePortGroup`), hosted beside the committed batch; Rust fuses them in
the same `memory_bytecode::verify::verify` call, before the column draw
(`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs:1107-1128`, column point at
line 1117; `crates/binary-jolt-verifier/src/verifier/memory/stream.rs:177-210`).

## Main definitions

* `ZicclsmCommittedChecks`, `ZicclsmAdmitted.committedMeta`: the admission checks of a committed
  mask-2 program at the layout's exponents, and its committed metadata.
* `StaticEncodesZicclsm`: the static table is the honest key of the mask-2 rows.
* `ZicclsmCommittedBytecode.InputHolds`, `ZicclsmCommittedBytecode.SumHolds`: the claims.
* `foldsFromColumnsZicclsm`: the folds from the sent columns.
* `zicclsmCommittedDraw`, `zicclsmCommittedBatch`, `zicclsmCommittedMirror`,
  `zicclsmStaticColDrawStage`, `zicclsmCommittedPortsDraw`, `zicclsmCommittedHostedBatch`: the
  pieces.
* `memoryBytecodeZicclsmCommittedPlainStage`, `memoryBytecodeZicclsmCommittedHostedStage`,
  `memoryBytecodeZicclsmCommittedStage`: the stage with no family, with one, and by occupancy.

## Main statements

* `memoryBytecodeZicclsmCommittedStage_of_any_eq_false`: with no family, the plain stage.

`Zicclsm/Committed/BytecodeCert.lean` certifies the stage and bounds its error.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive Interaction OracleComp
open MvPolynomial (C)
open BinaryJoltQed.Protocol
open BinaryJoltQed.Protocol.EvalContext (mleAt slice)
open BinaryJoltQed.Protocol.Tables (BytecodeGroup ofBool)
open BinaryJoltQed.Verifier.Transcript (F128)
open StraddlePort
open scoped ENNReal

/-! ## The committed metadata -/

/-- **The admission checks of a committed mask-2 program** at the layout's exponents: the final
PC passes `check_final_pc`, which gives the final row `f` from the metadata alone, and the image
region ends inside RAM. Rust runs both checks on the key's metadata
(`crates/binary-jolt-verifier/src/statement.rs::check_final_pc`, lines 553-585, and the
`ImageOutsideRam` rejection at line 115); `ZicclsmAdmitted.committedChecks` gives them from the
admitted instance. -/
structure ZicclsmCommittedChecks (adm : ZicclsmAdmitted) : Prop where
  /-- The final PC is 4-aligned, at or above `pc_base`, and its row lies below `2^b`. -/
  finalChecked : Verifier.FinalPcChecked adm.statement.program.pcBase adm.layout.logKBytecode
    adm.header.finalPc
  /-- The image region ends by `2^(log K_ram)` words. -/
  imageInRam : adm.statement.program.imageStart + 2 ^ adm.statement.program.logImageWords ≤
    2 ^ adm.layout.logKRam

/-- **Mask-2 admission runs both committed checks**: the admitted final-PC and image checks
(`ZicclsmAdmitted.finalChecked`, `ZicclsmAdmitted.imageInRam`), read at the layout's exponents,
which are the program's `log_K_bytecode` and the header's `log_K_ram`. -/
theorem ZicclsmAdmitted.committedChecks (adm : ZicclsmAdmitted) : ZicclsmCommittedChecks adm where
  finalChecked := by
    rw [adm.logKBytecode_eq]
    exact adm.finalChecked
  imageInRam := by
    rw [adm.logKRam_eq]
    exact adm.imageInRam

/-- **The committed metadata of a mask-2 program**: the fields the committed stages read, from
the statement, the header and the trusted program, with the mask-2 widths. -/
def ZicclsmAdmitted.committedMeta (adm : ZicclsmAdmitted) : CommittedMeta where
  logT := adm.layout.logT
  widths := adm.widths
  lowestAddress := adm.lowestAddress
  pcBase := adm.statement.program.pcBase
  entryPc := adm.statement.program.entryPc
  finalPc := adm.header.finalPc
  imageStart := adm.statement.program.imageStart
  logImageWords := adm.statement.program.logImageWords
  imageGeTwo := two_le_configuredLogImageWords adm.statement.program
  imageInRam := adm.committedChecks.imageInRam
  finalChecked := adm.committedChecks.finalChecked
  panic := adm.statement.panic
  io := adm.io
  inputs := adm.statement.inputs
  outputs := adm.statement.outputs
  protectedWords := adm.protectedWords

variable (adm : ZicclsmAdmitted)

/-- **The static table is the honest key of the mask-2 rows.** Row `k` of the bytecode face is
the packed mask-2 sheet row `k` (`Configured.packedSheet` at `zicclsmConfiguration`), and column
`64 w + i` of image row `r` is bit `i` of the program's image word at RAM word
`image_start + 4 r + w`, as in `StaticEncodes`. The key fills the bytecode face with the rows the
configuration's codec encodes (`crates/binary-jolt-prover/src/key.rs:464-484`,
`fill_static_rows`; `crates/binary-jolt-arith/src/codec.rs::Codec::for_configuration`). -/
structure StaticEncodesZicclsm {O : OracleBundle}
    (staticOf : O.Data → StaticTable adm.committedMeta.shape) : Prop where
  /-- The bytecode face is the packed mask-2 sheet of the admitted rows. -/
  bytecode : ∀ d k c, (staticOf d).bytecode k c =
    Configured.packedSheet zicclsmConfiguration adm.lowestAddress.toBitVec adm.pub k c
  /-- The image face holds the program's image words, bit `i` of word `w` in column `64 w + i`. -/
  image : ∀ d r (w : Fin 4) (i : Fin 64),
    (staticOf d).image r ⟨64 * w.val + i.val, by omega⟩ =
      (statementImageWord adm.statement
        (adm.statement.program.imageStart + 4 * r.val + w.val)).toBitVec.getLsbD i.val

/-! ## The input claims -/

namespace ZicclsmCommittedBytecode

open ZicclsmBytecode (group row readTable claimed)

variable {adm}

/-- **The halt table of the static rows**: `H(T_k)` on bytecode row `k`, the membership table of
a committed program. -/
def haltRow (tbl : StaticTable adm.committedMeta.shape)
    (k : Fin (2 ^ adm.layout.logKBytecode)) : F128 :=
  committedHaltTerm adm.statement.panic fun c => ofBool (tbl.bytecode k c)

/-- **The witness table of each term**: the weighted bytecode table of its group, and the halt
table for the membership term. -/
def table (x : ZicclsmBytecodeInput adm) (bits : adm.layout.BitTable)
    (tbl : StaticTable adm.committedMeta.shape) (t : ZicclsmBytecodeTerm adm) :
    Fin (2 ^ adm.layout.logKBytecode) → F128 :=
  match group t with
  | some e => readTable x bits e
  | none => haltRow tbl

/-- **The true value of term `t`**, `∑_k ρ_t(k) A_t(k)`; for `κ` it is `H(T_f)`. -/
def trueValue (x : ZicclsmBytecodeInput adm) (bits : adm.layout.BitTable)
    (tbl : StaticTable adm.committedMeta.shape) (t : ZicclsmBytecodeTerm adm) : F128 :=
  ∑ k, row x t k * table x bits tbl t k

/-- **The input claims hold** for the witness `bits` and the static table `tbl`: every term's
claimed value is its true value. The claims other than `κ` are those of the public mask-2 stage;
the claim of `κ` is `H(T_f) = 1`. -/
def InputHolds (x : ZicclsmBytecodeInput adm) (bits : adm.layout.BitTable)
    (tbl : StaticTable adm.committedMeta.shape) : Prop :=
  ∀ t, claimed x t = trueValue x bits tbl t

/-- **The polynomial of the batch**, `g = ∑_t γ_t ρ̃_t Ã_t` with the halt table for `κ`. -/
def summand (x : ZicclsmBytecodeInput adm) (γ : ZicclsmBytecodeTerm adm → F128)
    (bits : adm.layout.BitTable) (tbl : StaticTable adm.committedMeta.shape) :
    MvPolynomial (Fin adm.layout.logKBytecode) F128 :=
  ∑ t, C (γ t) * onePartProd [row x t, table x bits tbl t]

/-- **The claim after the draw**: the combined claim is the sum of `g` over the rows. -/
def SumHolds (x : ZicclsmBytecodeInput adm) (γ : ZicclsmBytecodeTerm adm → F128)
    (bits : adm.layout.BitTable) (tbl : StaticTable adm.committedMeta.shape) : Prop :=
  ZicclsmBytecode.inputClaim x γ = Hosted.cubeSum (summand x γ bits tbl)

/-- **The address claim with given folds** `∑_e h_e R̃_e(a)`. -/
def addressClaimWithFolds (x : ZicclsmBytecodeInput adm) (a : Fin adm.layout.logKBytecode → F128)
    (folds : BytecodeGroup → F128) (bits : adm.layout.BitTable) : F128 :=
  ∑ e, folds e * mleAt a (readTable x bits e)

end ZicclsmCommittedBytecode

open ZicclsmCommittedBytecode (addressClaimWithFolds)

/-! ## The folds from the sent columns -/

variable {adm} in
/-- **The five folds from the 256 sent columns `c` at `a_bc`** under mask 2, from public data
only. Each field of an RV64I term is a configured linear reading of the packed mask-2 lanes
(`SheetReading.Configured`) at the term's point, as in `ZicclsmBytecode.nativeRow`: the word
fields at `x_{0:6}`, the variant at `x_{10:16}`, the kinds at their slices of `x`, the register
fields at the register point; the PC and the fall-through PC come from the carry recurrence over
`a_bc` (`Exec.pcLift`). With a declared family the router fold adds the straddle term
`ĉ ∑_q code(q) Variant_q(c)`.
`crates/binary-jolt-verifier/src/public/bytecode.rs:631-761` (`fold_columns_in`), with the
straddle weight of lines 463-470 -/
def foldsFromColumnsZicclsm (x : ZicclsmBytecodeInput adm) (γ : ZicclsmBytecodeTerm adm → F128)
    (aBc : Fin adm.layout.logKBytecode → F128) (cols : Fin 256 → F128) : BytecodeGroup → F128 :=
  let cfg := zicclsmConfiguration
  let n := Configured.variantCount cfg
  let pcBase := adm.statement.program.pcBase.toBitVec
  let wP : Fin 64 → F128 := fun j => eq (slice x.x 0 6) (bits j)
  let pc := Exec.pcLift wP (Array.ofFn aBc) pcBase
  let ft := Exec.pcLift wP (Array.ofFn aBc) (pcBase + 4#64)
  let kind {m : ℕ} (l : ℕ) (digit : Bytecode.Variant → Option ℕ) :=
    weightedReading (n := 2 ^ m) (fun j => eq (slice x.x l m) (bits j))
      fun j => SheetReading.Configured.kind cfg digit cols j.val
  let reg (start : ℕ) :=
    weightedReading (fun j => eq (ZicclsmBytecode.registerPoint x.aRam) (bits j))
      (SheetReading.Configured.register cfg start cols)
  let code := ∑ q : Fin (2 ^ 6),
    ZicclsmBytecode.variantCode q * SheetReading.Configured.variant cfg cols q
  fun
  | .router => γ (.inl .imm) *
        weightedReading wP (SheetReading.Configured.imm cfg adm.lowestAddress.toBitVec cols) +
      γ (.inl .fallThroughPC) * ft +
      γ (.inl .pcPlusImm) * weightedReading wP (SheetReading.Configured.pcImm cfg pcBase cols) +
      γ (.inl .pc) * pc +
      γ (.inl .variant) * weightedReading (fun j => eq (slice x.x 10 6) (bits j))
        (SheetReading.Configured.variant cfg cols) +
      γ (.inl .shiftKind) * kind (m := 3) 12 (Configured.shiftDigit cfg) +
      γ (.inl .accessKind) * kind (m := 4) 11 (Configured.accessDigit cfg) +
      γ (.inl .keyKind) * kind (m := 3) 14 (Configured.keyDigit cfg) +
      γ (.inl .branch) * SheetReading.Configured.flag cfg (Configured.isBranch cfg) cols +
      ∑ s : Fin adm.occupancy.any.toNat, γ (.inr s) * code
  | .read => γ (.inl .rs1Ra) * reg n + γ (.inl .rs2Ra) * reg (n + 31) +
      γ (.inl .rdWaRead) * reg (n + 62)
  | .value => γ (.inl .rdWaWrite) * reg (n + 62) +
      γ (.inl .store) * SheetReading.Configured.flag cfg (Configured.isStore cfg) cols
  | .entry => γ (.inl .entry) * pc
  | .next => γ (.inl .next) * pc

/-! ## The outputs -/

/-- **The output of the mask-2 committed batch**: the input record, `γ`, the address point
`a_bc`, the address claim `z_bc` and the 256 sent columns.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs:903-911` counts the columns
that the batch sends. -/
structure ZicclsmCommittedBatchOut where
  /-- The input record. -/
  input : ZicclsmBytecodeInput adm
  /-- The coefficients `γ`. -/
  γ : ZicclsmBytecodeTerm adm → F128
  /-- The address point `a_bc`. -/
  aBc : Fin adm.layout.logKBytecode → F128
  /-- The address claim `z_bc`. -/
  zBc : F128
  /-- The sent columns `c` at `a_bc`. -/
  columns : Fin 256 → F128

/-- **The output of committed mask-2 `memory.bytecode`**: the input record, `γ`, `a_bc`, `z_bc`,
the folds from the sent columns and the face claim of `Face::Bytecode`.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::Output` (lines 50-59) -/
structure ZicclsmCommittedOutput where
  /-- The input record. -/
  input : ZicclsmBytecodeInput adm
  /-- The coefficients `γ`. -/
  γ : ZicclsmBytecodeTerm adm → F128
  /-- The address point `a_bc`. -/
  aBc : Fin adm.layout.logKBytecode → F128
  /-- The address claim `z_bc`. -/
  zBc : F128
  /-- The folds `h_e` from the sent columns. -/
  folds : BytecodeGroup → F128
  /-- The face claim of the bytecode face at `a_bc`. -/
  opening : StaticFaceClaim adm.committedMeta.shape .bytecode

variable {adm}

/-- **The true output claims of the batch**: `z_bc` is the true address claim at `a_bc` and the
sent columns are the bytecode face's columns at `a_bc`. -/
def ZicclsmCommittedBytecode.BatchPost (y : ZicclsmCommittedBatchOut adm)
    (bits : adm.layout.BitTable) (tbl : StaticTable adm.committedMeta.shape) : Prop :=
  y.zBc = ZicclsmBytecode.trueAddressClaim y.input y.γ y.aBc bits ∧
    y.columns = staticFaceColumns tbl .bytecode y.aBc

variable {O : OracleBundle}

/-- **The true output claims of committed mask-2 `memory.bytecode`**: `z_bc` is the address claim
with the output folds, the face claim holds and the bytecode mirror residuals vanish at `a_bc`. -/
def ZicclsmCommittedBytecode.Post (bitsOf : O.Data → adm.layout.BitTable)
    (staticOf : O.Data → StaticTable adm.committedMeta.shape)
    (y : ZicclsmCommittedOutput adm) (d : O.Data) : Prop :=
  y.zBc = addressClaimWithFolds y.input y.aBc y.folds (bitsOf d) ∧ y.opening.Holds staticOf d ∧
    BytecodeMirrorPending adm.layout y.input.r₃ y.aBc (bitsOf d)

/-! ## The pieces of the stage -/

variable (adm) (bitsOf : O.Data → adm.layout.BitTable)
  (staticOf : O.Data → StaticTable adm.committedMeta.shape) {PortIn : Type}

/-- **The draw of `γ`**, the 17 native coefficients and, with a declared family, `ĉ`: from the
input claims to the claim after the draw; the mirror claim and the port claims `PortPre` do not
depend on it. The claim after the draw is affine in `γ`, so the draw charges `1 / |F|`.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::draw_host_challenges`
(lines 354-363), which skips the halt check here -/
def zicclsmCommittedDraw (PortPre : PortIn → O.Data → Prop) :
    Stage O (ZicclsmBytecodeInput adm × PortIn) (ZicclsmBytecodeState adm PortIn) :=
  drawStage (ZicclsmBytecodeTerm adm → F128)
    (fun x d => (ZicclsmCommittedBytecode.InputHolds x.1 (bitsOf d) (staticOf d) ∧
      BytecodeMirrorRestricted adm.layout x.1.r₃ (bitsOf d)) ∧ PortPre x.2 d)
    (fun x d => PortPre x.claims.2 d ∧
      (ZicclsmCommittedBytecode.SumHolds x.claims.1 x.value (bitsOf d) (staticOf d) ∧
        BytecodeMirrorRestricted adm.layout x.claims.1.r₃ (bitsOf d)))
    (Fintype.card F128 : ℝ≥0∞)⁻¹

/-- **The mask-2 committed batch**: one member over the `b` address rounds of degree two. The
prover sends `z_bc` and the 256 columns `c`, and the term is `z_bc + γ_κ eq(f, a) H(c)`, with
`f` the final row of the metadata. The output record is `mk ⟨x, γ, a, z_bc, c⟩`, from which
`fst` reads the batch output back.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::native_terminal`
(lines 1046-1062) with
`crates/binary-jolt-verifier/src/stages/memory/bytecode/bytecode_read.rs::expected_in`
(lines 308-340) -/
def zicclsmCommittedBatch {Out : Type} (mk : ZicclsmCommittedBatchOut adm → Out)
    (fst : Out → ZicclsmCommittedBatchOut adm) :
    Batch O (ZicclsmBytecodeState adm PortIn) Out where
  Member := Unit
  rounds := adm.layout.logKBytecode
  window _ := .full
  degree _ := 2
  degree_pos _ := by omega
  deferred := none
  Points := Fin adm.layout.logKBytecode → F128
  SentOut := F128 × (Fin 256 → F128)
  points _ r := r
  claim x _ := ZicclsmBytecode.inputClaim x.claims.1 x.value
  term x a s _ := s.1 + x.value (.inl .kappa) * eqFinalMeta adm.committedMeta a *
    committedHaltTerm adm.committedMeta.panic s.2
  makeOutput x a _ s _ := mk ⟨x.claims.1, x.value, a, s.1, s.2⟩
  summand x d _ := ZicclsmCommittedBytecode.summand x.claims.1 x.value (bitsOf d) (staticOf d)
  honestSent x a d := (ZicclsmBytecode.trueAddressClaim x.claims.1 x.value a (bitsOf d),
    staticFaceColumns (staticOf d) .bytecode a)
  Pre x d := ZicclsmCommittedBytecode.SumHolds x.claims.1 x.value (bitsOf d) (staticOf d)
  Post y d := ZicclsmCommittedBytecode.BatchPost (fst y) (bitsOf d) (staticOf d)

/-- **The bytecode mirror claim as a side family of the committed batch**, as in the public
mask-2 stage. -/
def zicclsmCommittedMirror {Out : Type} (mk : ZicclsmCommittedBatchOut adm → Out)
    (fst : Out → ZicclsmCommittedBatchOut adm) (fst_mk : ∀ y, fst (mk y) = y) :
    (zicclsmCommittedBatch adm bitsOf staticOf (PortIn := PortIn) mk fst).Side
      {c // c ∈ bytecodeMirrorChunks adm.layout} where
  poly x d := bytecodeMirrorPoly adm.layout x.claims.1.r₃ (bitsOf d)
  degree_le _ _ := degreeOf_bytecodeMirrorPoly_le adm.layout _ _
  post y d := BytecodeMirrorPending adm.layout (fst y).input.r₃ (fst y).aBc (bitsOf d)
  post_iff x d r _ _ _ := by
    simp only [zicclsmCommittedBatch, fst_mk]
    exact (bytecodeMirrorPoly_eval_eq_zero_iff adm.layout x.claims.1.r₃ (bitsOf d) r).symm

/-- **The output of the draw of `ρ_col`**: the folds from the sent columns and the face claim of
the sent columns at `ρ_col`. -/
def zicclsmColumnOutput (y : ZicclsmCommittedBatchOut adm) (ρ : Fin 8 → F128) :
    ZicclsmCommittedOutput adm :=
  ⟨y.input, y.γ, y.aBc, y.zBc, foldsFromColumnsZicclsm y.input y.γ y.aBc y.columns,
    staticFaceClaimOf ⟨y.aBc, y.columns⟩ ρ⟩

/-- **The draw of the column point `ρ_col` of `Face::Bytecode`**, beside the claims `EPost` of the
port endpoints, which it passes on.

1. The verifier draws `ρ_col`.
2. It outputs the folds from the sent columns (`foldsFromColumnsZicclsm`) and the face claim of
   the sent columns at `ρ_col` (`staticFaceClaimOf`).

It checks nothing.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::verify` (lines 1107-1128),
which draws `ρ_col` at line 1117 -/
def zicclsmStaticColDrawStage {E : Type} (EPost : E → O.Data → Prop) :
    Stage O (ZicclsmCommittedBatchOut adm × E) (ZicclsmCommittedOutput adm × E) :=
  drawMapStage (Fin 8 → F128) (fun y ρ => (zicclsmColumnOutput adm y.1 ρ, y.2))
    (fun y d => (ZicclsmCommittedBytecode.BatchPost y.1 (bitsOf d) (staticOf d) ∧ EPost y.2 d) ∧
      BytecodeMirrorPending adm.layout y.1.input.r₃ y.1.aBc (bitsOf d))
    (fun y d => ZicclsmCommittedBytecode.Post bitsOf staticOf y.1 d ∧ EPost y.2 d)
    (Fintype.card F128 : ℝ≥0∞)⁻¹

/-! ## With no straddle family -/

/-- **Committed `memory.bytecode` under mask 2 with no straddle family**: the committed RV64I
construction on the mask-2 rows. The verifier draws the 17 coefficients, runs the committed batch
with its mirror side and draws `ρ_col`; it reports no endpoint values. -/
def memoryBytecodeZicclsmCommittedPlainStage {counts : DrawCounts} (K : Type) [Inhabited K]
    (Field : OccupiedSlot adm.occupancy → Type) :
    Stage O (ZicclsmBytecodeInput adm × PortIn)
      (ZicclsmCommittedOutput adm × Endpoints counts K Field) :=
  (zicclsmCommittedDraw adm bitsOf staticOf fun _ _ => True).seq
    (((zicclsmCommittedBatch adm bitsOf staticOf
        (fun y => (y, ZicclsmBytecode.noEndpoints)) Prod.fst).stageWithSide
      (zicclsmCommittedMirror adm bitsOf staticOf
        (fun y => (y, ZicclsmBytecode.noEndpoints)) Prod.fst fun _ => rfl)).seq
      (zicclsmStaticColDrawStage adm bitsOf staticOf fun _ _ => True) id) id

/-! ## With a straddle family -/

variable {counts : DrawCounts} (G : Geometry adm.occupancy counts)
  {K : Type} (keyOf : PortIn → K)
  (pubOf : PortIn → (s : OccupiedSlot adm.occupancy) →
    Publics (adm.occupancy.dim s.1) (counts.cycle s.1) (counts.base s.1))
  (table : K → (s : OccupiedSlot adm.occupancy) → G.Field s → O.Data →
    Fin (2 ^ 1) → Fin (2 ^ adm.occupancy.dim s.1) → F128)

/-- **The port draw beside the committed address claims**: `portsDrawStage` on the port model of
the public mask-2 stage, with the claim after `γ` and the mirror claim carried through.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs::prepare_ports_stream`
(lines 221-232) -/
def zicclsmCommittedPortsDraw : Stage O (ZicclsmBytecodeState adm PortIn)
    (WithValue (ZicclsmBytecodeState adm PortIn) (PortsDraw adm.occupancy counts)) :=
  (portsDrawStage (zicclsmPortModel adm G keyOf pubOf table)).besideKept id (·.claims) fun x d =>
    ZicclsmCommittedBytecode.SumHolds x.claims.1 x.value (bitsOf d) (staticOf d) ∧
      BytecodeMirrorRestricted adm.layout x.claims.1.r₃ (bitsOf d)

/-- **The committed batch with the port members**: the mask-2 committed batch extended by the
straddle port group, tail-aligned over `max(b, M + 1)` rounds.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:177-210` -/
def zicclsmCommittedHostedBatch :
    Batch O (ZicclsmBytecodeState adm PortIn ×
        WithValue (ZicclsmBytecodeState adm PortIn) (PortsDraw adm.occupancy counts))
      (ZicclsmCommittedBatchOut adm × Endpoints counts K G.Field) :=
  hostExtend (zicclsmCommittedBatch adm bitsOf staticOf id id)
    (straddlePortGroup (zicclsmPortModel adm G keyOf pubOf table))

/-- **Committed `memory.bytecode` under mask 2 with a straddle family**:

1. The verifier draws `γ`, with `ĉ` (`zicclsmCommittedDraw`).
2. It draws the port parameters (`zicclsmCommittedPortsDraw`).
3. It runs the committed batch with the port members (`zicclsmCommittedHostedBatch`), with the
   bytecode mirror side moved to the native rounds, and receives `z_bc`, the columns and the
   endpoint values.
4. It draws `ρ_col` and outputs the folds and the face claim (`zicclsmStaticColDrawStage`).

The output claims are those of `ZicclsmCommittedBytecode.Post` and the endpoint claims. -/
def memoryBytecodeZicclsmCommittedHostedStage :
    Stage O (ZicclsmBytecodeInput adm × PortIn)
      (ZicclsmCommittedOutput adm × Endpoints counts K G.Field) :=
  (zicclsmCommittedDraw adm bitsOf staticOf (PortGapsVanish adm G keyOf pubOf table)).seq
    ((zicclsmCommittedPortsDraw adm bitsOf staticOf G keyOf pubOf table).seq
      (((zicclsmCommittedHostedBatch adm bitsOf staticOf G keyOf pubOf table).stageWithSide
          (hostExtendSide (zicclsmCommittedMirror adm bitsOf staticOf id id fun _ => rfl))).seq
        (zicclsmStaticColDrawStage adm bitsOf staticOf
          (straddlePortGroup (zicclsmPortModel adm G keyOf pubOf table)).Post) id)
      fun w => (w.claims, w)) id

/-- **Committed `memory.bytecode` for `RV64I_Zicclsm`**: with no straddle family the plain
stage, with one the stage that hosts the port members. -/
def memoryBytecodeZicclsmCommittedStage [Inhabited K] :
    Stage O (ZicclsmBytecodeInput adm × PortIn)
      (ZicclsmCommittedOutput adm × Endpoints counts K G.Field) :=
  if adm.occupancy.any then memoryBytecodeZicclsmCommittedHostedStage adm bitsOf staticOf G
    keyOf pubOf table
  else memoryBytecodeZicclsmCommittedPlainStage adm bitsOf staticOf K G.Field

/-- **With no straddle family the stage is the plain stage**: the draw of the 17 coefficients,
the committed batch and the draw of `ρ_col`, the committed RV64I construction on the mask-2
rows. -/
theorem memoryBytecodeZicclsmCommittedStage_of_any_eq_false [Inhabited K]
    (h : adm.occupancy.any = false) :
    memoryBytecodeZicclsmCommittedStage adm bitsOf staticOf G keyOf pubOf table =
      memoryBytecodeZicclsmCommittedPlainStage adm bitsOf staticOf K G.Field := by
  simp only [memoryBytecodeZicclsmCommittedStage, h, Bool.false_eq_true, ite_false]

/-- **With a straddle family the stage hosts the port members.** -/
theorem memoryBytecodeZicclsmCommittedStage_of_any [Inhabited K]
    (h : adm.occupancy.any = true) :
    memoryBytecodeZicclsmCommittedStage adm bitsOf staticOf G keyOf pubOf table =
      memoryBytecodeZicclsmCommittedHostedStage adm bitsOf staticOf G keyOf pubOf table := by
  simp only [memoryBytecodeZicclsmCommittedStage, h, ite_true]

end BinaryJoltQed.Piop.Stages
