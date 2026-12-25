import BinaryJoltQed.Piop.Stages.Memory.Read
import BinaryJoltQed.Verifier.Stages.Memory.Bytecode

/-!
# The bytecode stage `memory.bytecode` as a draw and a batch

`memory.bytecode` reduces the claims about fields fetched from the public program, which
`router.cycles`, `memory.read` and `memory.value` leave at their cycle points, to one claim
`z_bc` at a bytecode address point `a_bc`, which `reduce.cycles` checks. Each fetched field at
cycle `j` is `∑_k BcRa[k, j] ρ(k)` for a public row function `ρ` read at a field point, where
`BcRa[k, j]` is one exactly when cycle `j` fetches row `k`. With `b = log K_bc` and the cycle
weights `E_e` of the five groups `e` (`eq(r₃, ·)`, `eq(r₄, ·)`, `eq(r₅, ·)`, `eq(0, ·)`,
`next(r₃, ·)`, `Tables.bytecodeCycleWeight`), each input claim is a *term* `t`
(`BytecodeTerm`) with a claimed value `c_t` (`claimedValue`) and a true value
`∑_k ρ_t(k) A_t(k)` (`trueValue`): for a fetched claim `A_t = R_e`, the weighted bytecode table
`R_e[k] = ∑_j E_e(j) BcRa[k, j]` of its group, and the true value is the field `ρ_t` fetched at
the cycle point. The input claims (`BytecodeInputHolds`) are `c_t = trueValue t` for every term:

* the fetched claims `imm`, `fall_through_pc`, `pc_plus_imm`, `pc`, `variant`, `shift_kind`,
  `access_kind`, `key_kind`, `branch` at `r₃`, `rs1_ra`, `rs2_ra`, `rd_wa` at `r₄` and `rd_wa`,
  `store` at `r₅`, each its fetched field at its point;
* the entry term: the PC fetched at cycle zero, read at the bit point `p`, is the entry PC;
* the next term: the PC fetched at the successor of each cycle, weighted by `next(r₃, ·)`, plus
  the final PC at the last cycle, is the `NextPC` claim plus `(∏_i r₃ᵢ) lift(final, p)`;
* the membership term: the variant lanes of the final row `f` sum to one, `A_κ` being their
  sum and `ρ_κ = eq(f, ·)`.

The block `memoryBytecode` is two stages in sequence:

```
protocol
  input x
  run drawn ← fun _ => (bytecodeDraw admitted bitsOf).script x
  run y, oracles o ← fun _ => (bytecodeBatch admitted bitsOf).stage.script drawn
  output y, oracles o
```

* The first `run` is the draw `bytecodeDraw` of the coefficients `γ_t` of the terms, which
  combine the claims into one, `c_in = ∑_t γ_t c_t` (`inputClaim`).
* The second `run` is the batch `bytecodeBatch` of one member over the `b` address rounds of
  degree two: its polynomial is `g = ∑_t γ_t ρ̃_t Ã_t` (`bytecodeSummand`), whose sum over the
  rows is `∑_t γ_t trueValue t`. The prover sends `z_bc`, and the verifier checks
  `v' = β (z_bc + γ_κ eq(f, a_bc) ∑_y col_y(a_bc))` over the variant lanes `y`.
* The output claim (`BytecodePost`) is `z_bc = ∑_e h_e R̃_e(a_bc)`, with the folds
  `h_e = ∑_{t ∈ e} γ_t ρ̃_t(a_bc)` (`bytecodeFold`), which the verifier computes and
  `reduce.cycles` reads.

The address rounds bind the digits of the bytecode chunks, so they reduce the mirror claim of
those chunks, a side family of the batch (`bytecodeMirror`), from `BytecodeMirrorRestricted` at
`r₃` to `BytecodeMirrorPending` at `r₃` and `a_bc` (`Memory/Mirror.lean`).

This file covers RV64I with a public program only: no committed program, continuation,
register pairs, advice, straddle or family consumers.

## Main definitions

* `BytecodeInput`, `BytecodeTerm`, `BytecodeOutput`: the input claims, the terms and the output.
* `termRow`, `termWeight`, `trueValue`, `claimedValue`, `BytecodeInputHolds`: the terms' tables
  and values and the true input claims.
* `inputClaim`, `bytecodeSummand`, `BytecodeSumHolds`: the combined claim, the polynomial and the
  claim after the draw.
* `bytecodeFold`, `honestAddressClaim`, `BytecodePost`: the folds and the true output claim.
* `bytecodeDraw`, `bytecodeBatch`, `bytecodeMirror`, `memoryBytecodeStage`, `memoryBytecode`:
  the draw, the batch, the mirror side, the stage and its block.

## Main statements

* `memoryBytecodeStage_errBound`: the error is `(2b + 2) / |F|`.
* `eval_memoryBytecode`: the verifier's checks on a full transcript.

`Memory/BytecodeCert.lean` certifies the stage (`memoryBytecodeStage_cert`).

## Implementation notes

Rust draws the coefficients one scalar at a time and the model draws them as one uniform
function `γ : BytecodeTerm → F`; no prover message falls between the scalars, so the two have
the same distribution. Rust's polynomial groups the terms by cycle weight,
`∑_e H̃_e R̃_e + γ_κ eq̃(f, ·) Ã_κ` with `H_e = ∑_{t ∈ e} γ_t ρ_t`; since the multilinear extension
is linear this is the polynomial `g`. Before the draw Rust checks that the final row is a halt
row of the kind that the panic bit selects (`check_public_halt`), a deterministic check that the
model omits: it only makes the verifier reject more. The membership term covers the part of it
that the identity needs.

## References

* `crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::from_upstream`
  (lines 101-169) assembles the claims.
* `crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::check_public_halt`
  (lines 258-282) checks the halt row.
* `crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::draw_host_challenges`
  (lines 285-292) draws `γ`.
* `crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::finish` (lines 296-323)
  computes the folds.
* `crates/binary-jolt-verifier/src/claims/bytecode_read.rs::BytecodeReadAddressSymbolic`: the
  degree two, `input_expression` (lines 543-651) and `output_value` (lines 472-493).
* `crates/binary-jolt-verifier/src/public/bytecode.rs::BytecodeWeights::row_parts`
  (lines 522-551) and `fold_pc` (lines 553-556): the row functions of each group.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive Interaction OracleComp
open MvPolynomial (C)
open BinaryJoltQed.Protocol
open BinaryJoltQed.Protocol.EvalContext (mleAt slice)
open BinaryJoltQed.Protocol.Tables (BytecodeGroup)
open BinaryJoltQed.Verifier (Admitted)
open BinaryJoltQed.Verifier.Transcript (F128)
open scoped ENNReal Interactive.Choreo.ProtocolNotation

variable (admitted : Admitted)

/-! ## The claims -/

/-- **The input claims of `memory.bytecode`**: the slot point `x` of `router.slots`, the RAM
address point `a_ram` of `memory.read`, whose top coordinates are the register point
(`registerPoint`), the cycle points `r₃`, `r₄`, `r₅` and the claimed values.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::from_upstream`
(lines 101-169) -/
structure BytecodeInput where
  /-- The slot point `x`; `p = x_{0:6}` is the bit point and the kind points are slices of it. -/
  x : Fin 17 → F128
  /-- The RAM address point `a_ram`. -/
  aRam : Fin admitted.logKRam → F128
  /-- The cycle point `r₃` of `router.cycles`. -/
  r₃ : Fin admitted.logT → F128
  /-- The cycle point `r₄` of `memory.read`. -/
  r₄ : Fin admitted.logT → F128
  /-- The cycle point `r₅` of `memory.value`. -/
  r₅ : Fin admitted.logT → F128
  /-- The claimed values. -/
  claims : Verifier.Stages.Memory.Bytecode.Claims

/-- **The terms of the input claim**, in the order in which Rust draws their coefficients.
`crates/binary-jolt-verifier/src/claims/bytecode_read.rs::BytecodeReadAddressChallenges`
(lines 346-370) -/
inductive BytecodeTerm
  | imm | fallThroughPC | pcPlusImm | pc | variant | shiftKind | accessKind | keyKind | branch
  | rs1Ra | rs2Ra | rdWaRead | rdWaWrite | store | entry | next | kappa
  deriving DecidableEq

/-- The terms form a finite type. -/
instance : Fintype BytecodeTerm :=
  ⟨{.imm, .fallThroughPC, .pcPlusImm, .pc, .variant, .shiftKind, .accessKind, .keyKind, .branch,
    .rs1Ra, .rs2Ra, .rdWaRead, .rdWaWrite, .store, .entry, .next, .kappa},
    fun t => by cases t <;> simp⟩

/-- **The cycle-weight group of each term**; the membership term has none.
`crates/binary-jolt-verifier/src/public/bytecode.rs::BytecodeWeights::row_parts` -/
def BytecodeTerm.group : BytecodeTerm → Option BytecodeGroup
  | .imm | .fallThroughPC | .pcPlusImm | .pc | .variant | .shiftKind | .accessKind | .keyKind
  | .branch => some .router
  | .rs1Ra | .rs2Ra | .rdWaRead => some .read
  | .rdWaWrite | .store => some .value
  | .entry => some .entry
  | .next => some .next
  | .kappa => none

variable {admitted}

/-- `eq(f, u)` for the final row `f` of the public program, zero when the final PC has no row,
which Rust rejects.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/bytecode_read.rs::BytecodeReadAddress::new`
(lines 47-74) -/
def eqFinalAt (u : Fin admitted.logKBytecode → F128) : F128 :=
  match admitted.pub.finalRow with
  | some f => eq (bits f) u
  | none => 0

/-- **The sum of the variant lanes** of the packed bytecode row `k`, one at a valid row.
`crates/binary-jolt-verifier/src/claims/bytecode_read.rs::BytecodeReadAddressSymbolic::membership`
-/
def laneSum (k : Fin (2 ^ admitted.logKBytecode)) : F128 :=
  ∑ y : Fin Batches.variantLanes,
    Tables.ofBool (packedSheet admitted.lowestAddress.toBitVec admitted.pub k
      (Fin.castLE (by decide) y))

/-- The weighted bytecode table `R_e[k] = ∑_j E_e(j) BcRa[k, j]` of group `e`. -/
def readTable (x : BytecodeInput admitted) (bits : BitTable admitted) (e : BytecodeGroup) :
    Fin (2 ^ admitted.logKBytecode) → F128 :=
  Tables.bytecodeWeighted admitted.widths (fieldTable bits)
    (Tables.bytecodeCycleWeight x.r₃ x.r₄ x.r₅ e)

/-- **The public row function `ρ_t` of each term**, read at its point: a word field at
`p = x_{0:6}` (`lift`), a kind selector at its slice of `x`, a register selector at the register
point, a flag, the PC for the entry and next terms, and `eq(f, ·)` for the membership term.
`crates/binary-jolt-verifier/src/public/bytecode.rs::BytecodeWeights::row_parts` -/
def termRow (x : BytecodeInput admitted) : BytecodeTerm → Fin (2 ^ admitted.logKBytecode) → F128
  | .imm => fun k => lift (admitted.pub.imm k) (slice x.x 0 6)
  | .fallThroughPC => fun k => lift (admitted.pub.ft k) (slice x.x 0 6)
  | .pcPlusImm => fun k => lift (admitted.pub.pcImm k) (slice x.x 0 6)
  | .pc | .entry | .next => fun k => lift (admitted.pub.pc k) (slice x.x 0 6)
  | .variant => fun k => mleAt (slice x.x 10 6) fun q => Tables.ofBool (admitted.pub.variant k q)
  | .shiftKind => fun k => mleAt (slice x.x 12 3) fun q =>
      Tables.ofBool (admitted.pub.shiftKind k q)
  | .accessKind => fun k => mleAt (slice x.x 11 4) fun q =>
      Tables.ofBool (admitted.pub.accessKind k q)
  | .keyKind => fun k => mleAt (slice x.x 14 3) fun q => Tables.ofBool (admitted.pub.keyKind k q)
  | .branch => fun k => Tables.ofBool (admitted.pub.branch k)
  | .rs1Ra => fun k => mleAt (registerPoint x.aRam) fun u => Tables.ofBool (admitted.pub.rs1Ra k u)
  | .rs2Ra => fun k => mleAt (registerPoint x.aRam) fun u => Tables.ofBool (admitted.pub.rs2Ra k u)
  | .rdWaRead | .rdWaWrite => fun k =>
      mleAt (registerPoint x.aRam) fun u => Tables.ofBool (admitted.pub.rdWa k u)
  | .store => fun k => Tables.ofBool (admitted.pub.store k)
  | .kappa => fun k => eqFinalAt (bits k)

/-- **The witness table `A_t` of each term**: the weighted bytecode table of its group, and the
lane sum for the membership term. -/
def termWeight (x : BytecodeInput admitted) (bits : BitTable admitted) (t : BytecodeTerm) :
    Fin (2 ^ admitted.logKBytecode) → F128 :=
  match t.group with
  | some e => readTable x bits e
  | none => laneSum

/-- **The true value of term `t`**, `∑_k ρ_t(k) A_t(k)`. -/
def trueValue (x : BytecodeInput admitted) (bits : BitTable admitted) (t : BytecodeTerm) : F128 :=
  ∑ k, termRow x t k * termWeight x bits t k

/-- **The claimed value of term `t`**: the claim itself for a fetched claim; `NextPC` plus the
final-PC term `(∏_i r₃ᵢ) lift(final, p)` for the next term; `lift(entry, p)` for the entry term;
one for the membership term.
`crates/binary-jolt-verifier/src/claims/bytecode_read.rs::BytecodeReadAddressSymbolic`
(`input_expression`, lines 543-651), with the entry and final PCs of
`crates/binary-jolt-verifier/src/stages/memory/bytecode/bytecode_read.rs::BytecodeReadAddress::new`
(lines 65-71) -/
def claimedValue (x : BytecodeInput admitted) : BytecodeTerm → F128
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
  | .entry => lift admitted.pub.entry (slice x.x 0 6)
  | .next => x.claims.nextPC + (∏ i, x.r₃ i) * lift admitted.pub.final (slice x.x 0 6)
  | .kappa => 1

/-- **The input claims hold** for the witness `bits`: every term's claimed value is its true
value (module docstring). -/
def BytecodeInputHolds (x : BytecodeInput admitted) (bits : BitTable admitted) : Prop :=
  ∀ t, claimedValue x t = trueValue x bits t

/-- **The combined input claim** `c_in = ∑_t γ_t c_t`. -/
def inputClaim (x : BytecodeInput admitted) (γ : BytecodeTerm → F128) : F128 :=
  ∑ t, γ t * claimedValue x t

/-- **The polynomial of the batch** in the `b` address variables, `g = ∑_t γ_t ρ̃_t Ã_t`.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/bytecode_read.rs::BytecodeReadAddress` -/
def bytecodeSummand (x : BytecodeInput admitted) (γ : BytecodeTerm → F128)
    (bits : BitTable admitted) : MvPolynomial (Fin admitted.logKBytecode) F128 :=
  ∑ t, C (γ t) * onePartProd [termRow x t, termWeight x bits t]

/-- **The claim after the draw**: the combined claim is the sum of `g` over the rows. -/
def BytecodeSumHolds (x : WithValue (BytecodeInput admitted) (BytecodeTerm → F128))
    (bits : BitTable admitted) : Prop :=
  inputClaim x.claims x.value = Hosted.cubeSum (bytecodeSummand x.claims x.value bits)

/-- **The fold `h_e` of group `e`** at the address point `a`: `∑_{t ∈ e} γ_t ρ̃_t(a)`.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::finish` (lines 296-323) -/
def bytecodeFold (x : BytecodeInput admitted) (γ : BytecodeTerm → F128)
    (a : Fin admitted.logKBytecode → F128) (e : BytecodeGroup) : F128 :=
  ∑ t, if t.group = some e then γ t * mleAt a (termRow x t) else 0

/-- **The true address claim** `z_bc = ∑_e h_e R̃_e(a)` at the address point `a`.
`crates/binary-jolt-verifier/src/claims/bytecode_read.rs::BytecodeReadCycleInputClaims` -/
def honestAddressClaim (x : BytecodeInput admitted) (γ : BytecodeTerm → F128)
    (a : Fin admitted.logKBytecode → F128) (bits : BitTable admitted) : F128 :=
  ∑ e, bytecodeFold x γ a e * mleAt a (readTable x bits e)

variable (admitted)

/-- **The output of `memory.bytecode`**: the input record, the coefficients `γ`, the address
point `a_bc` and the address claim `z_bc`. The folds are `bytecodeFold` of these.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::Output` (lines 48-57) -/
structure BytecodeOutput where
  /-- The input record. -/
  input : BytecodeInput admitted
  /-- The coefficients `γ`. -/
  γ : BytecodeTerm → F128
  /-- The address point `a_bc`, the round challenges. -/
  aBc : Fin admitted.logKBytecode → F128
  /-- The address claim `z_bc`. -/
  z : F128

variable {admitted}

/-- **The true output claim**: `z_bc` is the true address claim at `a_bc`. -/
def BytecodePost (y : BytecodeOutput admitted) (bits : BitTable admitted) : Prop :=
  y.z = honestAddressClaim y.input y.γ y.aBc bits

/-! ## The stage -/

variable (admitted) {O : OracleBundle} (bitsOf : O.Data → BitTable admitted)

/-- **The batch of `memory.bytecode`**: one member over the `b` address rounds of degree two,
from the claim after the draw. Its term at the sent `z_bc` is
`z_bc + γ_κ eq(f, a) ∑_y col_y(a)`, the column `col_y` being the extension of lane `y` of the
packed rows.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/mod.rs::MemoryBytecodeBatchSumchecks`
(lines 19-23), the term
`crates/binary-jolt-verifier/src/claims/bytecode_read.rs::BytecodeReadAddressSymbolic::output_value`
(lines 472-493) -/
def bytecodeBatch : Batch O (WithValue (BytecodeInput admitted) (BytecodeTerm → F128))
    (BytecodeOutput admitted) where
  Member := Unit
  rounds := admitted.logKBytecode
  window _ := .full
  degree _ := 2
  degree_pos _ := by omega
  deferred := none
  Points := Fin admitted.logKBytecode → F128
  SentOut := F128
  points _ r := r
  claim x _ := inputClaim x.claims x.value
  term x a z _ := z + x.value .kappa * eqFinalAt a * ∑ y : Fin Batches.variantLanes,
    mleAt a fun k => Tables.ofBool (packedSheet admitted.lowestAddress.toBitVec admitted.pub k
      (Fin.castLE (by decide) y))
  makeOutput x a _ z _ := ⟨x.claims, x.value, a, z⟩
  summand x d _ := bytecodeSummand x.claims x.value (bitsOf d)
  honestSent x a d := honestAddressClaim x.claims x.value a (bitsOf d)
  Pre x d := BytecodeSumHolds x (bitsOf d)
  Post y d := BytecodePost y (bitsOf d)

/-- **The bytecode mirror claim as a side family of the batch**, one polynomial per tested
bytecode chunk (`bytecodeMirrorPoly`), of degree at most two in each address round. -/
def bytecodeMirror : (bytecodeBatch admitted bitsOf).Side
    {c // c ∈ bytecodeMirrorChunks admitted} where
  poly x d := bytecodeMirrorPoly admitted x.claims.r₃ (bitsOf d)
  degree_le _ _ := degreeOf_bytecodeMirrorPoly_le admitted _ _
  post y d := BytecodeMirrorPending admitted y.input.r₃ y.aBc (bitsOf d)
  post_iff x d r _ _ _ :=
    (bytecodeMirrorPoly_eval_eq_zero_iff admitted x.claims.r₃ (bitsOf d) r).symm

/-- **The draw of `γ`**, from the input claims and the mirror claim to the claim after the draw
and the mirror claim, which the draw does not touch. From false input claims the draw makes the
claim after the draw true with probability at most `1 / |F|`: the claim is affine in `γ`.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::draw_host_challenges`
(lines 285-292) -/
def bytecodeDraw : Stage O (BytecodeInput admitted)
    (WithValue (BytecodeInput admitted) (BytecodeTerm → F128)) :=
  drawStage (BytecodeTerm → F128)
    (fun x d => BytecodeInputHolds x (bitsOf d) ∧ BytecodeMirrorRestricted admitted x.r₃ (bitsOf d))
    (fun x d => BytecodeSumHolds x (bitsOf d) ∧
      BytecodeMirrorRestricted admitted x.claims.r₃ (bitsOf d))
    (Fintype.card F128 : ℝ≥0∞)⁻¹

/-- **`memory.bytecode`** for the RV64I public program, from the input claims
(`BytecodeInputHolds`) and `BytecodeMirrorRestricted` to the true address claim
(`BytecodePost`) and `BytecodeMirrorPending`:

1. The verifier draws `γ` (`bytecodeDraw`).
2. It draws the batching coefficient `β`.
3. The `b` rounds of degree two run from `β c_in`, ending at `a_bc` with the final value `v'`.
4. The prover sends `z_bc`.
5. The verifier checks `v' = β (z_bc + γ_κ eq(f, a_bc) ∑_y col_y(a_bc))`.
6. It outputs `z_bc` at `a_bc` with `γ`, from which it computes the folds (`bytecodeFold`).

The mirror claim adds no message and no check. -/
def memoryBytecodeStage : Stage O (BytecodeInput admitted) (BytecodeOutput admitted) :=
  (bytecodeDraw admitted bitsOf).seq ((bytecodeBatch admitted bitsOf).stageWithSide
    (bytecodeMirror admitted bitsOf)) id

/-- **The error of `memory.bytecode`** is `(2b + 2) / |F|`: `1 / |F|` at `γ`, `1 / |F|` at `β`
and `2 / |F|` at each of the `b` rounds. -/
theorem memoryBytecodeStage_errBound : (memoryBytecodeStage admitted bitsOf).errBound =
    (2 * admitted.logKBytecode + 2 : ℝ≥0∞) / Fintype.card F128 := by
  have q : (Fintype.card F128 : NNReal) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
  have degree (j) : (bytecodeBatch admitted bitsOf).degree j = 2 := rfl
  have rounds : (bytecodeBatch admitted bitsOf).rounds = admitted.logKBytecode := rfl
  simp only [memoryBytecodeStage, Stage.seq, bytecodeDraw, drawStage, Batch.stageWithSide,
    BatchSpec.errBound, degree, Finset.sum_const, Finset.card_univ, Fintype.card_fin, rounds,
    nsmul_eq_mul, Nat.cast_ofNat, ENNReal.coe_div q]
  push_cast [div_eq_mul_inv]
  ring

/-- **The block of `memory.bytecode`**: the draw of `γ`, then the batch. -/
def memoryBytecode : Choreo.OracleScript (BytecodeInput admitted) O (BytecodeOutput admitted) O
    (memoryBytecodeStage admitted bitsOf).spec Unit Unit :=
  protocol
    input x
    run drawn ← fun _ => (bytecodeDraw admitted bitsOf).script x
    run y, oracles o ← fun _ => (bytecodeBatch admitted bitsOf).stage.script drawn
    output y, oracles o

/-- **The block is the script of the stage**, by definition. -/
theorem memoryBytecode_eq_script :
    memoryBytecode admitted bitsOf = (memoryBytecodeStage admitted bitsOf).script :=
  rfl

/-- **The transcript of `memory.bytecode`**: `γ`, `β`, the rounds and `z_bc`. -/
def bytecodeTranscript (γ : BytecodeTerm → F128) (β : Unit → F128)
    (rounds : OracleTranscript (bytecodeBatch admitted bitsOf).roundsSpec) (z : F128) :
    OracleTranscript (memoryBytecodeStage admitted bitsOf).spec :=
  (bytecodeDraw admitted bitsOf).seqTranscript (input := id)
    (bytecodeBatch admitted bitsOf).stage ⟨γ, ⟨⟩⟩
    ((bytecodeBatch admitted bitsOf).transcript β rounds z)

/-- **The verifier's checks**, in transcript order (steps 1-6 of `memoryBytecodeStage`): the
round checks of the decoded rounds from `β c_in`, which give `a_bc` and `v'`, then the terminal
check, and the output `z_bc` at `a_bc` with `γ`. -/
theorem eval_memoryBytecode (x : BytecodeInput admitted) (d : O.Data) (γ : BytecodeTerm → F128)
    (β : Unit → F128) (rounds : OracleTranscript (bytecodeBatch admitted bitsOf).roundsSpec)
    (z : F128) :
    (memoryBytecode admitted bitsOf x).eval d (bytecodeTranscript admitted bitsOf γ β rounds z) =
      let B := bytecodeBatch admitted bitsOf
      let claim := β () * inputClaim x γ
      let tr := B.decode claim rounds
      let a := B.point tr
      let v' := B.finalValue claim tr
      (B.roundChecks claim tr ++
          [⟨"terminal", decide (v' = β () * (z + γ .kappa * eqFinalAt a *
            ∑ y : Fin Batches.variantLanes, mleAt a fun k => Tables.ofBool
              (packedSheet admitted.lowestAddress.toBitVec admitted.pub k
                (Fin.castLE (by decide) y))))⟩],
        ⟨x, γ, a, z⟩, d) := by
  rw [memoryBytecode_eq_script]
  dsimp -zeta only [memoryBytecodeStage, bytecodeDraw, bytecodeTranscript]
  refine (eval_drawStage_seq (bytecodeBatch admitted bitsOf) _ x d γ β rounds z).trans ?_
  have one (f : (bytecodeBatch admitted bitsOf).Member → F128) : ∑ m, f m = f () :=
    Fintype.sum_unique (ι := Unit) f
  simp only [BatchSpec.Terminal, BatchSpec.residual, BatchSpec.combinedClaim, one,
    show (bytecodeBatch admitted bitsOf).deferred = none from rfl,
    ne_eq, not_true_eq_false, false_or, Option.map_none]
  erw [BatchSpec.expected_of_full _ (fun _ => rfl) rfl, one]
  rfl

end BinaryJoltQed.Piop.Stages
