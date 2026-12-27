import BinaryJoltQed.Piop.Stages.Beside
import BinaryJoltQed.Piop.Stages.Memory.Bytecode
import BinaryJoltQed.Piop.Stages.Ports.Relations
import BinaryJoltQed.Piop.Stages.Zicclsm.Admitted

/-!
# `memory.bytecode` for `RV64I_Zicclsm`

Under mask 2 the bytecode stage keeps the reduction of the RV64I stage (`Memory/Bytecode.lean`):
the claims that `router.cycles`, `memory.read` and `memory.value` leave about the fields fetched
from the public program become one address claim `z_bc` at a bytecode address point `a_bc`. The
terms, their row functions and their weighted bytecode tables are those of the RV64I stage, read
on the mask-2 rows. Three things change.

* **The halt check** reads the halt variant's selector under the mask-2 configuration
  (`zicclsmHaltCheck`, `Constraints.Run.FinalRowHalts` at `zicclsmConfiguration`). The selectors
  of `SUCCESS` and `EBREAK` are those of RV64I: a dense selector position depends only on whether
  the configuration has `ADVICE` (`crates/binary-jolt-arith/src/configuration.rs:122-129`), and
  mask 2 does not.
* **The straddle code term.** When a straddle family is declared, `router.cycles` leaves the
  claim `Code(r₃)`, the kind code of the access of the instruction fetched at each cycle, weighted
  by `eq(r₃, ·)`. The stage reduces it as one more term of the router group, under an 18th
  coefficient `ĉ`: its row function is the kind code of the row's variant (`straddleCode`), and
  its claimed value is the sent `Code(r₃)` (`draw_challenges`,
  `crates/binary-jolt-verifier/src/stages/memory/bytecode/bytecode_read.rs:355-380`, and the
  `StraddleFold` term of `input_in`, lines 285-297), with the row weight of
  `crates/binary-jolt-verifier/src/public/bytecode.rs:463-470`.
* **The port members.** When a family is declared, the verifier draws the port parameters
  (`portsDrawStage`) after `γ` and hosts the port members of the declared families beside the
  address batch (`hostExtend` with `straddlePortGroup`): Rust fuses `reduce.ports` into
  `memory.bytecode` (`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:179-241`).

With no family the stage is the RV64I construction read on the mask-2 rows: the halt check, the
draw of the 17 coefficients and the address batch with its mirror side
(`memoryBytecodeZicclsmStage_of_any_eq_false`).

## Main definitions

* `ZicclsmBytecodeTerm`, `ZicclsmBytecodeInput`, `ZicclsmBytecodeOutput`: the terms, the input
  claims and the output.
* `ZicclsmBytecode.InputHolds`, `ZicclsmBytecode.SumHolds`, `ZicclsmBytecode.Post`: the claims.
* `zicclsmHaltCheck`: the mask-2 halt check.
* `zicclsmBytecodeBatch`, `zicclsmBytecodeMirror`, `zicclsmBytecodeDraw`,
  `zicclsmHaltCheckStage`, `zicclsmPortsDraw`, `zicclsmHostedBatch`: the pieces.
* `memoryBytecodeZicclsmPlainStage`, `memoryBytecodeZicclsmHostedStage`,
  `memoryBytecodeZicclsmStage`: the stage with no family, with one, and by occupancy.

## Main statements

* `zicclsmHaltCheck_iff`: the check passes exactly when the final row is the claimed halt.
* `memoryBytecodeZicclsmStage_of_any_eq_false`: with no family, the stage with no port members.

`Zicclsm/BytecodeCert.lean` certifies the stage and bounds its error.

## References

* `crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::check_public_halt`
  (lines 325-349) and `draw_host_challenges` (lines 354-363).
* `crates/binary-jolt-verifier/src/public/bytecode/halt.rs::HaltSuccessor::matches_encoded`: the
  halt test of the configuration's packed row.
* `crates/binary-jolt-verifier/src/claims/bytecode_read.rs::BytecodeReadAddressSymbolic`
  (`input_expression`, lines 561-674; `output_value`, lines 487-511).
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive Interaction OracleComp
open MvPolynomial (C)
open BinaryJoltQed.Protocol
open BinaryJoltQed.Protocol.EvalContext (mleAt slice)
open BinaryJoltQed.Protocol.Tables (BytecodeGroup)
open BinaryJoltQed.Bytecode (Configuration Variant)
open BinaryJoltQed.Piop.Straddle (kindCodeField)
open BinaryJoltQed.Verifier.Transcript (F128)
open StraddlePort
open scoped ENNReal Interactive.Choreo.ProtocolNotation

variable (adm : ZicclsmAdmitted)

/-! ## The terms and the claims -/

/-- **The terms of the mask-2 input claim**: the 17 terms of the RV64I stage, then the straddle
code term when a straddle family is declared. Rust draws the 17 native coefficients, then the
straddle coefficient `ĉ` when the batch has the straddle shape (no consumer claim exists under
mask 2: `Exit` needs `ap` and `Advice` needs `adv`).
`crates/binary-jolt-verifier/src/stages/memory/bytecode/bytecode_read.rs::draw_challenges`
(lines 355-380), `crates/binary-jolt-verifier/src/claims/bytecode_read.rs::catalogue`
(lines 56-63) -/
abbrev ZicclsmBytecodeTerm : Type :=
  BytecodeTerm ⊕ Fin adm.occupancy.any.toNat

/-- **The input claims of the mask-2 `memory.bytecode`**: the slot point `x`, the RAM address
point `a_ram`, the cycle points `r₃`, `r₄`, `r₅`, the claimed openings, and the straddle code
claim `Code(r₃)` that `router.cycles` sends when a family is declared.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::upstream_cells`
(lines 157-223); the code claim is the first of the router's straddle cells
(`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::StraddleValues`,
lines 115-120) -/
structure ZicclsmBytecodeInput where
  /-- The slot point `x`; `p = x_{0:6}` is the bit point and the kind points are slices of it. -/
  x : Fin 17 → F128
  /-- The RAM address point `a_ram`. -/
  aRam : Fin adm.layout.logKRam → F128
  /-- The cycle point `r₃` of `router.cycles`. -/
  r₃ : Fin adm.layout.logT → F128
  /-- The cycle point `r₄` of `memory.read`. -/
  r₄ : Fin adm.layout.logT → F128
  /-- The cycle point `r₅` of `memory.value`. -/
  r₅ : Fin adm.layout.logT → F128
  /-- The claimed openings that `router.cycles`, `memory.read` and `memory.value` leave. -/
  claims : Verifier.Stages.Memory.Bytecode.Claims
  /-- The straddle code claim `Code(r₃)`, present when a family is declared. -/
  code : Fin adm.occupancy.any.toNat → F128

namespace ZicclsmBytecode

variable {adm}

/-- **The register point** `a_reg`: the top five coordinates of `a_ram`. Admission gives
`log K_ram ≥ 5` (`RamExponentTooSmall`,
`crates/binary-jolt-verifier/src/statement.rs:594`); below it the missing coordinates read 0. -/
def registerPoint {n : ℕ} (aRam : Fin n → F128) (i : Fin 5) : F128 :=
  if h : n - 5 + i.val < n then aRam ⟨n - 5 + i.val, h⟩ else 0

/-- `eq(f, u)` for the final row `f` of the public program, zero when the final PC has no row.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/bytecode_read.rs::BytecodeReadAddress::new`
(lines 49-74) -/
def eqFinalAt (u : Fin adm.layout.logKBytecode → F128) : F128 :=
  match adm.pub.finalRow with
  | some f => eq (bits f) u
  | none => 0

/-- The variant lanes of the mask-2 packed sheet lie in its 256 lanes. -/
theorem variantCount_le_256 : Configured.variantCount zicclsmConfiguration ≤ 256 :=
  (Configured.variantCount_le _).trans (by decide)

/-- **The sum of the variant lanes** of the mask-2 packed bytecode row `k`, one at a valid row.
`crates/binary-jolt-verifier/src/claims/bytecode_read.rs::BytecodeReadAddressSymbolic::membership`
(lines 513-526), over `LaneLayout::new(configuration).variant` -/
def laneSum (k : Fin (2 ^ adm.layout.logKBytecode)) : F128 :=
  ∑ y : Fin (Configured.variantCount zicclsmConfiguration),
    Tables.ofBool (Configured.packedSheet zicclsmConfiguration adm.lowestAddress.toBitVec adm.pub k
      (Fin.castLE variantCount_le_256 y))

/-- **The sum of the variant columns at `a`**, the extension of `laneSum` at `a`.
`crates/binary-jolt-verifier/src/claims/bytecode_read.rs::BytecodeReadAddressSymbolic::output_value`
(lines 487-511) -/
def variantColumnSum (a : Fin adm.layout.logKBytecode → F128) : F128 :=
  ∑ y : Fin (Configured.variantCount zicclsmConfiguration),
    mleAt a fun k => Tables.ofBool (Configured.packedSheet zicclsmConfiguration
      adm.lowestAddress.toBitVec adm.pub k (Fin.castLE variantCount_le_256 y))

/-- **The straddle kind code of the variant at selector position `q`**: `kindCodeField` of the
access kind of its mask-2 line, zero without an access kind. A kind that never straddles has code
zero, whose field element is zero.
`crates/binary-jolt-verifier/src/public/bytecode.rs:463-470` -/
def variantCode (q : Fin (2 ^ 6)) : F128 :=
  ((Configured.variantAt zicclsmConfiguration q.val).bind fun v =>
    (v.lineFor zicclsmConfiguration).access.bind (·.kind)).elim 0 kindCodeField

/-- **The straddle code of bytecode row `k`**: the code of its variant, zero on an invalid row,
which selects no variant. Rust adds `ĉ · tag_lift(code)` to the router fold of every variant with
a straddling access kind (`crates/binary-jolt-verifier/src/public/bytecode.rs:463-470`), and
`row_parts` reads the fold of the row's variant (lines 522-550). -/
def straddleCode (k : Fin (2 ^ adm.layout.logKBytecode)) : F128 :=
  ∑ q : Fin (2 ^ 6), Tables.ofBool (adm.pub.variant k q) * variantCode q

/-- **The weighted bytecode table** `R_e[k] = ∑_j E_e(j) BcRa[k, j]` of group `e`. -/
def readTable (x : ZicclsmBytecodeInput adm) (bits : adm.layout.BitTable) (e : BytecodeGroup) :
    Fin (2 ^ adm.layout.logKBytecode) → F128 :=
  Tables.bytecodeWeighted adm.widths (bitsField bits) (Tables.bytecodeCycleWeight x.r₃ x.r₄ x.r₅ e)

/-- **The cycle-weight group of each term**: that of the RV64I term, and the router group for
the straddle code term, whose claim `router.cycles` leaves at `r₃`. -/
def group : ZicclsmBytecodeTerm adm → Option BytecodeGroup :=
  Sum.elim BytecodeTerm.group fun _ => some .router

/-- **The public row function of an RV64I term**, read at its point, as in `termRow`.
`crates/binary-jolt-verifier/src/public/bytecode.rs::BytecodeWeights::row_parts` -/
def nativeRow (x : ZicclsmBytecodeInput adm) :
    BytecodeTerm → Fin (2 ^ adm.layout.logKBytecode) → F128
  | .imm => fun k => lift (adm.pub.imm k) (slice x.x 0 6)
  | .fallThroughPC => fun k => lift (adm.pub.ft k) (slice x.x 0 6)
  | .pcPlusImm => fun k => lift (adm.pub.pcImm k) (slice x.x 0 6)
  | .pc | .entry | .next => fun k => lift (adm.pub.pc k) (slice x.x 0 6)
  | .variant => fun k => mleAt (slice x.x 10 6) fun q => Tables.ofBool (adm.pub.variant k q)
  | .shiftKind => fun k => mleAt (slice x.x 12 3) fun q => Tables.ofBool (adm.pub.shiftKind k q)
  | .accessKind => fun k => mleAt (slice x.x 11 4) fun q =>
      Tables.ofBool (adm.pub.accessKind k q)
  | .keyKind => fun k => mleAt (slice x.x 14 3) fun q => Tables.ofBool (adm.pub.keyKind k q)
  | .branch => fun k => Tables.ofBool (adm.pub.branch k)
  | .rs1Ra => fun k => mleAt (registerPoint x.aRam) fun u => Tables.ofBool (adm.pub.rs1Ra k u)
  | .rs2Ra => fun k => mleAt (registerPoint x.aRam) fun u => Tables.ofBool (adm.pub.rs2Ra k u)
  | .rdWaRead | .rdWaWrite => fun k =>
      mleAt (registerPoint x.aRam) fun u => Tables.ofBool (adm.pub.rdWa k u)
  | .store => fun k => Tables.ofBool (adm.pub.store k)
  | .kappa => fun k => eqFinalAt (bits k)

/-- **The public row function of each term**: the RV64I row function, and the straddle code for
the straddle code term. -/
def row (x : ZicclsmBytecodeInput adm) :
    ZicclsmBytecodeTerm adm → Fin (2 ^ adm.layout.logKBytecode) → F128 :=
  Sum.elim (nativeRow x) fun _ => straddleCode

/-- **The witness table of each term**: the weighted bytecode table of its group, and the lane
sum for the membership term. -/
def table (x : ZicclsmBytecodeInput adm) (bits : adm.layout.BitTable)
    (t : ZicclsmBytecodeTerm adm) : Fin (2 ^ adm.layout.logKBytecode) → F128 :=
  match group t with
  | some e => readTable x bits e
  | none => laneSum

/-- **The true value of term `t`**, `∑_k ρ_t(k) A_t(k)`. -/
def trueValue (x : ZicclsmBytecodeInput adm) (bits : adm.layout.BitTable)
    (t : ZicclsmBytecodeTerm adm) : F128 :=
  ∑ k, row x t k * table x bits t k

/-- **The claimed value of an RV64I term**, as in `claimedValue`. -/
def nativeClaimed (x : ZicclsmBytecodeInput adm) : BytecodeTerm → F128
  | .imm => x.claims.imm
  | .fallThroughPC => x.claims.fallThroughPC
  | .pcPlusImm => x.claims.pcPlusImm
  | .pc => x.claims.pc
  | .variant => x.claims.variant
  | .shiftKind => x.claims.shiftKind
  | .accessKind => x.claims.accessKind
  | .keyKind => x.claims.keyKind
  | .branch => x.claims.branch
  | .rs1Ra => x.claims.rs1Ra
  | .rs2Ra => x.claims.rs2Ra
  | .rdWaRead => x.claims.rdWaRead
  | .rdWaWrite => x.claims.rdWaWrite
  | .store => x.claims.store
  | .entry => lift adm.pub.entry (slice x.x 0 6)
  | .next => x.claims.nextPC + (∏ i, x.r₃ i) * lift adm.pub.final (slice x.x 0 6)
  | .kappa => 1

/-- **The claimed value of each term**: the RV64I claimed value, and the sent `Code(r₃)` for the
straddle code term. -/
def claimed (x : ZicclsmBytecodeInput adm) : ZicclsmBytecodeTerm adm → F128 :=
  Sum.elim (nativeClaimed x) x.code

/-- **The input claims hold** for the witness `bits`: every term's claimed value is its true
value. For the RV64I terms these are the claims of `BytecodeInputHolds` on the mask-2 rows; the
straddle code term says that `Code(r₃)` is the kind code fetched at each cycle, weighted by
`eq(r₃, ·)`. -/
def InputHolds (x : ZicclsmBytecodeInput adm) (bits : adm.layout.BitTable) : Prop :=
  ∀ t, claimed x t = trueValue x bits t

/-- **The combined input claim** `c_in = ∑_t γ_t c_t`. -/
def inputClaim (x : ZicclsmBytecodeInput adm) (γ : ZicclsmBytecodeTerm adm → F128) : F128 :=
  ∑ t, γ t * claimed x t

/-- **The polynomial of the address batch** in the `b` address variables,
`g = ∑_t γ_t ρ̃_t Ã_t`. -/
def summand (x : ZicclsmBytecodeInput adm) (γ : ZicclsmBytecodeTerm adm → F128)
    (bits : adm.layout.BitTable) : MvPolynomial (Fin adm.layout.logKBytecode) F128 :=
  ∑ t, C (γ t) * onePartProd [row x t, table x bits t]

/-- **The claim after the draw**: the combined claim is the sum of `g` over the rows. -/
def SumHolds (x : ZicclsmBytecodeInput adm) (γ : ZicclsmBytecodeTerm adm → F128)
    (bits : adm.layout.BitTable) : Prop :=
  inputClaim x γ = Hosted.cubeSum (summand x γ bits)

/-- **The fold `h_e` of group `e`** at the address point `a`: `∑_{t ∈ e} γ_t ρ̃_t(a)`.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::finish` -/
def fold (x : ZicclsmBytecodeInput adm) (γ : ZicclsmBytecodeTerm adm → F128)
    (a : Fin adm.layout.logKBytecode → F128) (e : BytecodeGroup) : F128 :=
  ∑ t, if group t = some e then γ t * mleAt a (row x t) else 0

/-- **The true address claim** `z_bc = ∑_e h_e R̃_e(a)` at the address point `a`. -/
def trueAddressClaim (x : ZicclsmBytecodeInput adm) (γ : ZicclsmBytecodeTerm adm → F128)
    (a : Fin adm.layout.logKBytecode → F128) (bits : adm.layout.BitTable) : F128 :=
  ∑ e, fold x γ a e * mleAt a (readTable x bits e)

end ZicclsmBytecode

open ZicclsmBytecode

/-- **The output of the mask-2 address reduction**: the input record, the coefficients `γ`, the
address point `a_bc` and the address claim `z_bc`, as `BytecodeOutput`.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::Output` (lines 50-59) -/
structure ZicclsmBytecodeOutput where
  /-- The input record. -/
  input : ZicclsmBytecodeInput adm
  /-- The coefficients `γ`. -/
  γ : ZicclsmBytecodeTerm adm → F128
  /-- The address point `a_bc`, the round challenges. -/
  aBc : Fin adm.layout.logKBytecode → F128
  /-- The address claim `z_bc`. -/
  zBc : F128

variable {adm}

/-- **The true output claim**: `z_bc` is the true address claim at `a_bc`. -/
def ZicclsmBytecode.Post (y : ZicclsmBytecodeOutput adm) (bits : adm.layout.BitTable) : Prop :=
  y.zBc = ZicclsmBytecode.trueAddressClaim y.input y.γ y.aBc bits

/-! ## The halt check -/

/-- `Configured.SelectsVariant` is decided by a scan of the 64 selector positions. -/
local instance {cfg : Configuration} {w : Layout.ChunkWidths}
    (pub : Tables.PublicRows (Tables.logKRam w) (Tables.logKBytecode w))
    (k : Fin (2 ^ Tables.logKBytecode w)) (v : Variant) :
    Decidable (Configured.SelectsVariant cfg w pub k v) := by
  unfold Configured.SelectsVariant
  infer_instance

variable (adm) in
/-- **The mask-2 halt check**: the checked final row exists, sets the mask-2 selector of
`haltVariant panic`, has zero low 32 immediate bits, and its two source register indicators have
equal XORs. It is `haltCheck` with the selector of `RV64I_Zicclsm`: Rust's test reads the halt
variant's lane of the configuration's packed row.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::check_public_halt`
(lines 325-349), `crates/binary-jolt-verifier/src/public/bytecode/halt.rs::HaltSuccessor::variant`
-/
def zicclsmHaltCheck : Bool :=
  match adm.pub.finalRow with
  | none => false
  | some f =>
    decide (Configured.SelectsVariant zicclsmConfiguration adm.widths adm.pub f
        (haltVariant adm.statement.panic)) &&
      decide ((adm.pub.imm f).setWidth 32 = 0#32) &&
      decide (registerXor (adm.pub.rs1Ra f) = registerXor (adm.pub.rs2Ra f))

/-- The admitted mask-2 rows pass the PC range check: the program's packed rows do
(`TrustedProgram.pcRange`), and the public rows are the statement's. -/
theorem ZicclsmAdmitted.pcRange : adm.pub.PcRangeFits := by
  rw [adm.pub_eq]
  have key : ∀ b, b = adm.statement.program.logKBytecode →
      (statementPublicRows adm.statement adm.io adm.header.finalPc adm.layout.logKRam b).PcRangeFits
      := by
    rintro _ rfl
    exact ⟨adm.statement.program.pcRange.aligned, adm.statement.program.pcRange.fits⟩
  exact key _ adm.logKBytecode_eq

/-- On mask-2 rows, a row that selects a variant is valid: an invalid row sets no selector. -/
theorem ZicclsmAdmitted.valid_of_selectsVariant {f : Fin (2 ^ adm.layout.logKBytecode)}
    {v : Variant} (h : Configured.SelectsVariant zicclsmConfiguration adm.widths adm.pub f v) :
    adm.pub.valid f = true := by
  obtain ⟨q, hq, -⟩ := h
  by_contra hv
  have := (adm.encoded.invalid f (by simpa using hv)).1 q
  rw [hq] at this
  cases this

variable (adm) in
/-- **The mask-2 halt check passes exactly when the final row is the claimed halt**, with the
mask-2 selector (`Constraints.Run.FinalRowHalts` at `zicclsmConfiguration`). -/
theorem zicclsmHaltCheck_iff : zicclsmHaltCheck adm = true ↔
    Constraints.Run.FinalRowHalts zicclsmConfiguration adm.widths adm.pub adm.statement.panic := by
  unfold zicclsmHaltCheck Constraints.Run.FinalRowHalts
  constructor
  · intro h
    split at h
    · cases h
    · rename_i f hf
      simp only [Bool.and_eq_true, decide_eq_true_eq] at h
      obtain ⟨⟨hs, hi⟩, hr⟩ := h
      exact ⟨adm.pcRange, f, hf, adm.valid_of_selectsVariant hs, hs, hi, hr⟩
  · rintro ⟨-, f, hf, -, hs, hi, hr⟩
    rw [hf]
    simp only [Bool.and_eq_true, decide_eq_true_eq]
    exact ⟨⟨hs, hi⟩, hr⟩

/-! ## The pieces of the stage -/

variable (adm) {O : OracleBundle} (bitsOf : O.Data → adm.layout.BitTable) {PortIn : Type}

/-- The input claims of the address reduction, beside the claims `PortPre` of the port input. -/
abbrev ZicclsmBytecodeState (PortIn : Type) : Type :=
  WithValue (ZicclsmBytecodeInput adm × PortIn) (ZicclsmBytecodeTerm adm → F128)

/-- **The mask-2 address batch**: one member over the `b` address rounds of degree two, from the
claim after the draw, with term `z_bc + γ_κ eq(f, a) ∑_y col_y(a)`. The output record is
`mk ⟨x, γ, a, z_bc⟩`, from which `fst` reads the address output back (`fst_mk`).
`crates/binary-jolt-verifier/src/stages/memory/bytecode/mod.rs::MemoryBytecodeBatchSumchecks`
(lines 20-24), the term
`crates/binary-jolt-verifier/src/claims/bytecode_read.rs::BytecodeReadAddressSymbolic::output_value`
(lines 487-511) -/
def zicclsmBytecodeBatch {Out : Type} (mk : ZicclsmBytecodeOutput adm → Out)
    (fst : Out → ZicclsmBytecodeOutput adm) :
    Batch O (ZicclsmBytecodeState adm PortIn) Out where
  Member := Unit
  rounds := adm.layout.logKBytecode
  window _ := .full
  degree _ := 2
  degree_pos _ := by omega
  deferred := none
  Points := Fin adm.layout.logKBytecode → F128
  SentOut := F128
  points _ r := r
  claim x _ := ZicclsmBytecode.inputClaim x.claims.1 x.value
  term x a z _ :=
    z + x.value (.inl .kappa) * ZicclsmBytecode.eqFinalAt a * ZicclsmBytecode.variantColumnSum a
  makeOutput x a _ z _ := mk ⟨x.claims.1, x.value, a, z⟩
  summand x d _ := ZicclsmBytecode.summand x.claims.1 x.value (bitsOf d)
  honestSent x a d := ZicclsmBytecode.trueAddressClaim x.claims.1 x.value a (bitsOf d)
  Pre x d := ZicclsmBytecode.SumHolds x.claims.1 x.value (bitsOf d)
  Post y d := ZicclsmBytecode.Post (fst y) (bitsOf d)

/-- **The bytecode mirror claim as a side family of the mask-2 batch**, one polynomial per
tested bytecode chunk, of degree at most two in each address round, as `bytecodeMirror`. -/
def zicclsmBytecodeMirror {Out : Type} (mk : ZicclsmBytecodeOutput adm → Out)
    (fst : Out → ZicclsmBytecodeOutput adm) (fst_mk : ∀ y, fst (mk y) = y) :
    (zicclsmBytecodeBatch adm bitsOf (PortIn := PortIn) mk fst).Side
      {c // c ∈ bytecodeMirrorChunks adm.layout} where
  poly x d := bytecodeMirrorPoly adm.layout x.claims.1.r₃ (bitsOf d)
  degree_le _ _ := degreeOf_bytecodeMirrorPoly_le adm.layout _ _
  post y d := BytecodeMirrorPending adm.layout (fst y).input.r₃ (fst y).aBc (bitsOf d)
  post_iff x d r _ _ _ := by
    simp only [zicclsmBytecodeBatch, fst_mk]
    exact (bytecodeMirrorPoly_eval_eq_zero_iff adm.layout x.claims.1.r₃ (bitsOf d) r).symm

/-- **The public halt check** under mask 2: the verifier runs `zicclsmHaltCheck` and passes the
input on. It reads only public data. Its input claims are the address input claims, the mirror
claim, the claimed halt and the claims `PortPre` of the port input; its output claims drop the
claimed halt, which a passing check establishes.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::check_public_halt`
(lines 325-349) -/
def zicclsmHaltCheckStage (PortPre : PortIn → O.Data → Prop) :
    Stage O (ZicclsmBytecodeInput adm × PortIn) (ZicclsmBytecodeInput adm × PortIn) :=
  checkStage "public halt" (fun _ => zicclsmHaltCheck adm) id
    (fun x d => ((ZicclsmBytecode.InputHolds x.1 (bitsOf d) ∧
      BytecodeMirrorRestricted adm.layout x.1.r₃ (bitsOf d)) ∧ PortPre x.2 d) ∧
      Constraints.Run.FinalRowHalts zicclsmConfiguration adm.widths adm.pub adm.statement.panic)
    fun x d => (ZicclsmBytecode.InputHolds x.1 (bitsOf d) ∧
      BytecodeMirrorRestricted adm.layout x.1.r₃ (bitsOf d)) ∧ PortPre x.2 d

/-- **The draw of `γ`**, the 17 native coefficients and, with a declared family, `ĉ`: from the
input claims to the claim after the draw; the mirror claim and the port claims `PortPre` do not
depend on it. The claim after the draw is affine in `γ`, so the draw charges `1 / |F|`.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/bytecode_read.rs::draw_challenges`
(lines 355-380) -/
def zicclsmBytecodeDraw (PortPre : PortIn → O.Data → Prop) :
    Stage O (ZicclsmBytecodeInput adm × PortIn) (ZicclsmBytecodeState adm PortIn) :=
  drawStage (ZicclsmBytecodeTerm adm → F128)
    (fun x d => (ZicclsmBytecode.InputHolds x.1 (bitsOf d) ∧
      BytecodeMirrorRestricted adm.layout x.1.r₃ (bitsOf d)) ∧ PortPre x.2 d)
    (fun x d => PortPre x.claims.2 d ∧ (ZicclsmBytecode.SumHolds x.claims.1 x.value (bitsOf d) ∧
      BytecodeMirrorRestricted adm.layout x.claims.1.r₃ (bitsOf d)))
    (Fintype.card F128 : ℝ≥0∞)⁻¹

/-! ## With no straddle family -/

/-- The endpoint values the stage reports with no family: there are none to report. -/
def ZicclsmBytecode.noEndpoints {occ : ZicclsmOccupancy} {Field : OccupiedSlot occ → Type} :
    Endpoints Field :=
  ⟨fun _ => 0, fun _ _ => 0⟩

/-- **`memory.bytecode` under mask 2 with no straddle family**: the RV64I construction on the
mask-2 rows. The verifier checks the mask-2 halt, draws the 17 coefficients and runs the address
batch with its mirror side; it reports no endpoint values. -/
def memoryBytecodeZicclsmPlainStage (Field : OccupiedSlot adm.occupancy → Type) :
    Stage O (ZicclsmBytecodeInput adm × PortIn) (ZicclsmBytecodeOutput adm × Endpoints Field) :=
  (zicclsmHaltCheckStage adm bitsOf fun _ _ => True).seq
    ((zicclsmBytecodeDraw adm bitsOf fun _ _ => True).seq
      ((zicclsmBytecodeBatch adm bitsOf (fun y => (y, noEndpoints)) Prod.fst).stageWithSide
        (zicclsmBytecodeMirror adm bitsOf (fun y => (y, noEndpoints)) Prod.fst fun _ => rfl)) id)
    id

/-! ## With a straddle family -/

variable {counts : DrawCounts} (G : Geometry adm.occupancy counts)
  (pubOf : PortIn → (s : OccupiedSlot adm.occupancy) →
    Publics (adm.occupancy.dim s.1) (counts.cycle s.1) (counts.base s.1))
  (table : (s : OccupiedSlot adm.occupancy) → G.Field s → O.Data →
    Fin (2 ^ adm.occupancy.dim s.1) → F128)

/-- **The port model of the stage**: the concrete straddle port model `Geometry.model` on the
public data `pubOf` of the port input. -/
abbrev zicclsmPortModel :
    StraddlePortModel adm.occupancy counts O (ZicclsmBytecodeState adm PortIn) :=
  G.model (fun x => pubOf x.claims.2) table

/-- **The port claims**: every port member's gap is the zero polynomial in the port draw, the
input claim of `portsDrawStage`. -/
def PortGapsVanish (p : PortIn) (d : O.Data) : Prop :=
  ∀ m, (G.products m).gap (pubOf p m.slot) (fun f => table m.slot f d) (tauIdx m.slot) = 0

/-- **The port draw beside the address claims**: `portsDrawStage` on the port model, with the
claim after `γ` and the mirror claim carried through, which the draw keeps.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs::prepare_ports_stream`
(lines 221-232) -/
def zicclsmPortsDraw : Stage O (ZicclsmBytecodeState adm PortIn)
    (WithValue (ZicclsmBytecodeState adm PortIn) (PortsDraw adm.occupancy counts)) :=
  (portsDrawStage (zicclsmPortModel adm G pubOf table)).besideKept id (·.claims) fun x d =>
    ZicclsmBytecode.SumHolds x.claims.1 x.value (bitsOf d) ∧
      BytecodeMirrorRestricted adm.layout x.claims.1.r₃ (bitsOf d)

/-- **The address batch with the port members**: the mask-2 address batch extended by the
straddle port group, tail-aligned over `max(b, M + 1)` rounds.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:179-241` -/
def zicclsmHostedBatch :
    Batch O (ZicclsmBytecodeState adm PortIn ×
        WithValue (ZicclsmBytecodeState adm PortIn) (PortsDraw adm.occupancy counts))
      (ZicclsmBytecodeOutput adm × Endpoints G.Field) :=
  hostExtend (zicclsmBytecodeBatch adm bitsOf id id)
    (straddlePortGroup (zicclsmPortModel adm G pubOf table))

/-- **`memory.bytecode` under mask 2 with a straddle family**:

1. The verifier checks the mask-2 halt (`zicclsmHaltCheckStage`).
2. It draws `γ`, with `ĉ` (`zicclsmBytecodeDraw`).
3. It draws the port parameters (`zicclsmPortsDraw`).
4. It runs the address batch with the port members (`zicclsmHostedBatch`), with the bytecode
   mirror side moved to the native rounds, and receives `z_bc` and the endpoint values.

The output claims are the true address claim, the endpoint claims and the bytecode mirror claim. -/
def memoryBytecodeZicclsmHostedStage :
    Stage O (ZicclsmBytecodeInput adm × PortIn) (ZicclsmBytecodeOutput adm × Endpoints G.Field) :=
  (zicclsmHaltCheckStage adm bitsOf (PortGapsVanish adm G pubOf table)).seq
    ((zicclsmBytecodeDraw adm bitsOf (PortGapsVanish adm G pubOf table)).seq
      ((zicclsmPortsDraw adm bitsOf G pubOf table).seq
        ((zicclsmHostedBatch adm bitsOf G pubOf table).stageWithSide
          (hostExtendSide (zicclsmBytecodeMirror adm bitsOf id id fun _ => rfl)))
        fun w => (w.claims, w)) id) id

/-- **`memory.bytecode` for `RV64I_Zicclsm`**: with no straddle family the plain stage, with one
the stage that hosts the port members. -/
def memoryBytecodeZicclsmStage :
    Stage O (ZicclsmBytecodeInput adm × PortIn) (ZicclsmBytecodeOutput adm × Endpoints G.Field) :=
  if adm.occupancy.any then memoryBytecodeZicclsmHostedStage adm bitsOf G pubOf table
  else memoryBytecodeZicclsmPlainStage adm bitsOf G.Field

/-- **With no straddle family the stage is the plain stage**: the halt check, the draw of the 17
coefficients and the address batch, the RV64I construction on the mask-2 rows. -/
theorem memoryBytecodeZicclsmStage_of_any_eq_false (h : adm.occupancy.any = false) :
    memoryBytecodeZicclsmStage adm bitsOf G pubOf table =
      memoryBytecodeZicclsmPlainStage adm bitsOf G.Field := by
  simp only [memoryBytecodeZicclsmStage, h, Bool.false_eq_true, ite_false]

/-- **With a straddle family the stage hosts the port members.** -/
theorem memoryBytecodeZicclsmStage_of_any (h : adm.occupancy.any = true) :
    memoryBytecodeZicclsmStage adm bitsOf G pubOf table =
      memoryBytecodeZicclsmHostedStage adm bitsOf G pubOf table := by
  simp only [memoryBytecodeZicclsmStage, h, ite_true]

end BinaryJoltQed.Piop.Stages
