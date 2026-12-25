import BinaryJoltQed.Piop.Stages.BatchSide
import BinaryJoltQed.Piop.Stages.Memory.Mirror
import BinaryJoltQed.Piop.Stages.Seq
import BinaryJoltQed.Piop.Stages.WindowTable

/-!
# The memory read stage `memory.read` as a draw and a batch

`memory.read` reduces the read claims of `router.cycles` at the bit point `p` and the cycle point
`r₃` to claims about seven values. A table written at a field point stands for its multilinear
extension there (`T̃` in `WindowTable.lean`). With `a = log K_ram` and `t = log T`, the input
claims are six (`Memory.Read.InputHolds`) and the mirror claim:

* `rs1 = Rs1(p, r₃)`, `rs2 = Rs2(p, r₃)`, `rdPre = RdPre(p, r₃)` and `ramRead = RamRead(p, r₃)`;
* `P(p, r₃) = 0` for the protected-write residual `P` (`protectedResidual`);
* `IoMask(k) (RamFinal(k, p) + ValIo(k, p)) = 0` at every RAM word `k` (`outputResidual`);
* for each RAM chunk `c` that Rust tests (`readRamChunks`), the one-hot mirror residual of the
  chunk with its cycle variables set to `r₃` is zero in its digit variables (`RamMirrorRestricted`).

The block `memoryRead` is two stages in sequence:

```
protocol
  input x
  run drawn ← fun _ => (readDraw admitted bitsOf).script x
  run y, oracles o ← fun _ => (readBatch (ReadConfig.native admitted) bitsOf).stage.script drawn
  output y, oracles o
```

* `x` is the input claims of `router.cycles` above; `o` is the committed data, which
  `memory.read` passes on unchanged.
* The first `run` is the draw `readDraw`: the verifier draws `τ ∈ Fᵃ`, `γ = (γ₀, γ₁, γ₂)` and
  `γ_p`, and `drawn` holds them beside the claims `x`.
* The second `run` is the batch `readBatch` of three members over `a + t` rounds of degree three.
  Round `j < a` binds address bit `j` and round `a + i` binds cycle bit `i`, each least
  significant first, so the batch point is `(a_ram, r₄)`, and the top five address coordinates
  `a_reg = (a_ram)_{a−5..a−1}` are bound in rounds `a − 5` to `a − 1`.
* The output `y` is the claims that the seven sent values are the openings below, with `r₃`.

The members and their idle factors (`Batch.lean`) are:

* registers read checking, on rounds `a − 5` to `a + t − 1`, `s_R = ∏_{j < a−5} (1 − (a_ram)_j)`;
* RAM read checking, on all rounds, `s_M = 1`;
* the RAM output check, on rounds `0` to `a − 1`, `s_O = ∏_{i < t} (1 − (r₄)_i)`.

The output claims (`Memory.Read.outputLanguage`) say that the seven sent values are openings at
five points: `rs1Ra = Rs1Ra(a_reg, r₄)`, `rs2Ra = Rs2Ra(a_reg, r₄)`, `rdWa = RdWa(a_reg, r₄)`,
`registersVal = RegVal(a_reg, p, r₄)`, `ramRa = RamRa(a_ram, r₄)`,
`ramVal = RamVal_{γ_p}(a_ram, p, r₄)` and `ramFinal = RamFinal(a_ram, p)`, where `RamVal_{γ_p}`
is the RAM state with the protection term of `γ_p` (`Tables.protectedRamVal`). The address rounds
also bind the digit variables of the RAM chunks, so they reduce the mirror claim, a side family
of the batch (`readMirror`, `Memory/Mirror.lean`), to the claim that each residual vanishes at
`r₃` and the chunk's slice of `a_ram` (`RamMirrorPending`), which `reduce.cycles` consumes.

This file covers RV64I with a public program: no continuation, register pairs, ports or private
inputs.

## Main definitions

* `ReadDraws`, `ReadPoint`, `ReadStageOutput`, `ReadMember`: the draws before the batch, the batch
  point, the output and the members; `ReadMember.window`, `ReadMember.factors`: each member's
  rounds and factor tables.
* `ReadSumsHold`: the claims after the draws, that each member's claim is its sum over the cube.
* `readDraw`, `readBatch`, `readMirror`: the draw, the batch and the mirror claim on the batch.
* `memoryReadStage`, `memoryRead`, `readTranscript`: the stage, its block and its transcript.

## Main statements

* `memoryReadStage_pre`, `memoryReadStage_post`: the stage's input and output claims.
* `memoryReadStage_errBound`: the stage's error is `(4a + 3t + 1) / |F|`.
* `memoryRead_eq_script`: the block is the script of the stage, by `rfl`.
* `eval_memoryRead`: the verifier's checks on a full transcript, in transcript order.

`Memory/ReadCert.lean` certifies the stage (`memoryReadStage_cert`).

## Implementation notes

Here `γ 0`, `γ 1`, `γ 2` are Rust's `rs1`, `rs2`, `rd` coefficients, in draw order; the older
library writes them `γ_1, γ_2, γ_3`. Rust draws `τ` in a first phase and `γ`, `γ_p` in a second;
here they are one draw of a triple. Apart from the grinding nonces, which this model omits, no
prover message falls between the three draws, and a uniform triple has the distribution of three
uniform draws. `from_upstream` rejects read claims that do not share one bit point and one cycle
point, which `ReadInput` absorbs by holding one `p` and one `r₃`, and a bit point other than that
of `router.slots`, which the composition absorbs by taking `p` from `router.slots`. Rust's result
also carries `protection_weight = γ_p C̃(a_ram)`, where `C` is the indicator of the protected RAM
words (`Tables.protectedMask`), and the output check's evaluation of the public inputs, both
functions of the output claims and the public program. Rust draws the batching coefficients one
scalar per member in sequence (`crates/binary-jolt-verifier/src/stages/engine.rs::verify`,
lines 711-715), and the model draws them as one uniform function `β : ReadMember → F`; no prover
message falls between the scalar draws, so the two have the same distribution.

## References

* `sections/04_piop.tex`, batch 3, as in `Memory.Read.protocol`.
* `crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::verify_stream` (lines 353-405):
  `from_upstream` draws `τ` (lines 307-315), `finish_read` draws `γ` (lines 131-133) and
  `RamProtection::draw` draws `γ_p` (line 195, with no ports); `RamProtection::output`
  (lines 241-258).
* `crates/binary-jolt-verifier/src/stages/memory/read/mod.rs::MemoryReadBatchSumchecks`
  (lines 24-31), the batch.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive Interaction OracleComp
open BinaryJoltQed.Protocol
open BinaryJoltQed.Protocol.EvalContext (mleAt)
open BinaryJoltQed.Verifier (Admitted)
open BinaryJoltQed.Verifier.Transcript (F128)
open BinaryJoltQed.Piop.Memory.Read
open scoped ENNReal Interactive.Choreo.ProtocolNotation

section Batch

variable (config : ReadConfig)

/-- **The challenges drawn before the batch**, in transcript order. -/
structure ReadDraws where
  /-- The output-check point `τ`, drawn in `from_upstream`. -/
  τ : Fin config.logKRam → F128
  /-- The coefficients `γ₀, γ₁, γ₂` of the reads of `rs1`, `rs2` and `rd`, drawn in
  `finish_read`. -/
  γ : Fin 3 → F128
  /-- The protection coefficient `γ_p`, drawn in `RamProtection::draw`. -/
  γp : F128

/-- The draws are the triple `(τ, γ, γ_p)`. -/
def ReadDraws.equiv :
    (Fin config.logKRam → F128) × (Fin 3 → F128) × F128 ≃ ReadDraws config where
  toFun d := ⟨d.1, d.2.1, d.2.2⟩
  invFun d := (d.τ, d.γ, d.γp)
  left_inv _ := rfl
  right_inv _ := rfl

/-- The verifier draws the triple `(τ, γ, γ_p)` uniformly. -/
instance : SampleableType (ReadDraws config) :=
  .ofEquiv (ReadDraws.equiv config)

/-- **The batch point** `(a_ram, r₄)`. -/
structure ReadPoint where
  /-- The address point `a_ram`, the first `a` round challenges. -/
  aRam : Fin config.logKRam → F128
  /-- The cycle point `r₄`, the last `t` round challenges. -/
  r₄ : Fin config.logT → F128

/-- **The output claims of the stage**: the openings and the cycle point `r₃` of the input claims,
at which the mirror claim sets the cycle variables. -/
structure ReadStageOutput where
  /-- The bit point, the batch point, `γ_p` and the seven sent values. -/
  openings : ReadOutput config
  /-- The cycle point `r₃`. -/
  r₃ : Fin config.logT → F128

/-- **The three members of the batch**, in the order of the Rust batch. -/
inductive ReadMember
  /-- Registers read checking. -/
  | registers
  /-- RAM read checking. -/
  | ram
  /-- The RAM output check. -/
  | output
  deriving DecidableEq

/-- The three members form a finite type, as `BatchSpec.Member` asks. -/
instance : Fintype ReadMember :=
  ⟨{.registers, .ram, .output}, fun m => by cases m <;> simp⟩

/-- A sum over the members is the sum of its three terms. -/
theorem ReadMember.sum_univ {M : Type} [AddCommMonoid M] (f : ReadMember → M) :
    ∑ m, f m = f .registers + f .ram + f .output := by
  rw [show (Finset.univ : Finset ReadMember) = {.registers, .ram, .output} from rfl]
  simp [add_assoc]

/-- **The rounds in which each member is bound.** The registers member reads only the top five
address coordinates, so it is bound in rounds `a − 5` to `a + t − 1`; the RAM member is bound in
all rounds, and the output check in the `a` address rounds.
`crates/binary-jolt-verifier/src/proof.rs::DimensionedRelation::point_offset` (lines 260-267),
`crates/binary-jolt-verifier/src/stages/memory/read/ram_output_check.rs::point_offset`
(lines 195-203) -/
def ReadMember.window : ReadMember → MemberWindow (config.logKRam + config.logT)
  | .registers => .range (config.logKRam - 5) (5 + config.logT)
      (by have : 5 ≤ config.logKRam := config.ramBound; omega)
  | .ram => .full
  | .output => .range 0 config.logKRam (by omega)

/-- The registers member is idle exactly in the low `a − 5` address rounds. -/
theorem ReadMember.mem_idle_registers {j : Fin (config.logKRam + config.logT)} :
    j ∈ (ReadMember.window config .registers).idle ↔ j.val < config.logKRam - 5 := by
  have : 5 ≤ config.logKRam := config.ramBound
  rw [ReadMember.window, MemberWindow.mem_idle_range]
  omega

/-- The output check is idle exactly in the `t` cycle rounds. -/
theorem ReadMember.mem_idle_output {j : Fin (config.logKRam + config.logT)} :
    j ∈ (ReadMember.window config .output).idle ↔ config.logKRam ≤ j.val := by
  rw [ReadMember.window, MemberWindow.mem_idle_range]
  omega

/-- **The factor tables of each member** on the cube of all `a + t` rounds, for the witness
`bits`, the bit point `p`, the cycle point `r₃` and the draws, at the address index `k` and the
cycle index `j` of a Boolean point, where `lowAddressZero` and `cycleZero` are the indicators that
the low `a − 5` address bits, respectively the `t` cycle bits, of the point are zero: for the
registers `lowAddressZero · eq(r₃, j)`,
`γ₀ Rs1Ra + γ₁ Rs2Ra + γ₂ RdWa` and `RegVal(p)`; for the RAM `eq(r₃, j)`, `RamRa` and
`RamVal_{γ_p}(p)`; for the output check `eq(τ, k) · cycleZero`, `IoMask` and
`RamFinal(p) + ValIo(p)`. -/
def ReadMember.factors (x : WithValue (ReadInput config) (ReadDraws config))
    (bits : ReadBits config) : ReadMember → Fin 3 → BooleanPoint config → F128
  | .registers => registersFactors config bits x.claims.p x.claims.r₃ x.value.γ
  | .ram => ramReadFactors config bits x.claims.p x.claims.r₃ x.value.γp
  | .output => outputFactors config bits x.claims.p x.value.τ

/-! ## The claims after the draws -/

/-- **The claims after the draws** hold for the witness `bits`: each member's claim is its sum
over the cube. The registers claim `γ₀ rs1 + γ₁ rs2 + γ₂ rdPre` is the same combination of
`Rs1(p, r₃)`, `Rs2(p, r₃)` and `RdPre(p, r₃)`, the RAM claim `ramRead` is
`RamRead(p, r₃) + γ_p P(p, r₃)`, and the output residual vanishes at `τ`. -/
structure ReadSumsHold (x : WithValue (ReadInput config) (ReadDraws config))
    (bits : ReadBits config) : Prop where
  /-- `γ₀ rs1 + γ₁ rs2 + γ₂ rdPre = γ₀ Rs1(p, r₃) + γ₁ Rs2(p, r₃) + γ₂ RdPre(p, r₃)`. -/
  registers : x.value.γ 0 * x.claims.rs1Value + x.value.γ 1 * x.claims.rs2Value +
      x.value.γ 2 * x.claims.rdPreValue =
    x.value.γ 0 * twoPartValue x.claims.p x.claims.r₃
        (Tables.rs1 config.widths (readFieldTable bits) config.pub) +
      x.value.γ 1 * twoPartValue x.claims.p x.claims.r₃
        (Tables.rs2 config.widths (readFieldTable bits) config.pub) +
      x.value.γ 2 * twoPartValue x.claims.p x.claims.r₃
        (Tables.rdPre config.widths (readFieldTable bits) config.pub)
  /-- `ramRead = RamRead(p, r₃) + γ_p P(p, r₃)`. -/
  ram : x.claims.ramReadValue =
    twoPartValue x.claims.p x.claims.r₃
        (Tables.ramRead config.widths (readFieldTable bits) config.pub) +
      x.value.γp * twoPartValue x.claims.p x.claims.r₃ (protectedResidual config bits)
  /-- `∑_k eq(τ, k) IoMask(k) (RamFinal(k, p) + ValIo(k, p)) = 0`. -/
  output : mleAt x.value.τ (outputResidual config bits x.claims.p) = 0

/-! ## The batch -/

variable {O : OracleBundle} (bitsOf : O.Data → ReadBits config)

/-- **The memory read batch**, over the `a + t` rounds of degree three, on the windows
`ReadMember.window`, from the claims after the draws `ReadSumsHold` (field `Pre`). The members'
claims are `γ₀ rs1 + γ₁ rs2 + γ₂ rdPre`, `ramRead` and `0`, their polynomials are the products of
their factor tables (`ReadMember.factors`) on their windows, and their terms are the field
`term` below. The honest prover sends the openings of the module docstring (`trueValues`), and
the output claims say that the sent values are those openings.
`crates/binary-jolt-verifier/src/stages/memory/read/mod.rs::MemoryReadBatchSumchecks`
(lines 24-31); in the same folder, the factors that the verifier derives, `derive_output_term`,
and the terms, `expected_output`, of `registers_read_checking.rs::RegistersReadChecking` (lines 168
and 191), `ram_read_checking.rs::RamReadChecking` (lines 194 and 226) and
`ram_output_check.rs::RamOutputCheck` (lines 134 and 168). The term formulas themselves are
`crates/binary-jolt-verifier/src/claims/registers_read_checking.rs::output_expression` (line 194),
`crates/binary-jolt-verifier/src/claims/ram/read_checking.rs::output_expression` (line 127) and
`crates/binary-jolt-verifier/src/claims/ram/output_check.rs::output_expression` (line 69) -/
def readBatch : Batch O (WithValue (ReadInput config) (ReadDraws config))
    (ReadStageOutput config) where
  Member := ReadMember
  rounds := config.logKRam + config.logT
  window := ReadMember.window config
  degree _ := 3
  degree_pos _ := by omega
  deferred := none
  Points := ReadPoint config
  SentOut := ReadValues
  points _ r := ⟨fun i => r (Fin.castAdd config.logT i), fun i => r (Fin.natAdd config.logKRam i)⟩
  claim x
    | .registers => x.value.γ 0 * x.claims.rs1Value + x.value.γ 1 * x.claims.rs2Value +
        x.value.γ 2 * x.claims.rdPreValue
    | .ram => x.claims.ramReadValue
    | .output => 0
  term x point v
    | .registers => eq x.claims.r₃ point.r₄ *
        (x.value.γ 0 * v.rs1Ra + x.value.γ 1 * v.rs2Ra + x.value.γ 2 * v.rdWa) * v.registersVal
    | .ram => eq x.claims.r₃ point.r₄ * v.ramRa * v.ramVal
    | .output => eq x.value.τ point.aRam *
        mleAt point.aRam (Tables.ioMask config.widths config.pub) *
        (v.ramFinal + twoPartValue point.aRam x.claims.p (Tables.valIo config.widths config.pub))
  makeOutput x point _ v _ := ⟨⟨x.claims.p, point.aRam, point.r₄, x.value.γp, v⟩, x.claims.r₃⟩
  summand x d m :=
    (ReadMember.window config m).tableProduct (ReadMember.factors config x (bitsOf d) m)
  honestSent x point d := trueValues config (bitsOf d) x.claims.p x.value.γp point.aRam point.r₄
  Pre x d := ReadSumsHold config x (bitsOf d)
  Post y d := y.openings.values =
    trueValues config (bitsOf d) y.openings.p y.openings.γp y.openings.aRam y.openings.r₄

/-- **The mirror claim as a side family of the batch**, one polynomial per RAM chunk that Rust
tests (`readMirrorPoly`): the input claim is `RamMirrorRestricted` at `r₃`, the output claim is
`RamMirrorPending` at `r₃` and `a_ram`. The degree is at most two in each address round and zero
in each cycle round (`degreeOf_readMirrorPoly_le`), within the batch's degree three. -/
def readMirror : (readBatch config bitsOf).Side {c // c ∈ readRamChunks config} where
  poly x d := readMirrorPoly config x.claims.r₃ (bitsOf d)
  degree_le _ _ j i := (degreeOf_readMirrorPoly_le config _ _ j i).trans (by
    show _ ≤ 3; split <;> omega)
  post y d := RamMirrorPending config (readRamChunks config) y.r₃ y.openings.aRam (bitsOf d)
  post_iff x d r _ _ _ := (readMirrorPoly_eval_eq_zero_iff config x.claims.r₃ (bitsOf d) r).symm

/-- The registers member's idle factor is `s_R = ∏_{j < a−5} (1 − (a_ram)_j)`. -/
theorem ReadMember.idleScale_registers (r : Fin (config.logKRam + config.logT) → F128) :
    (ReadMember.window config .registers).idleScale r =
      ∏ j : Fin config.logKRam with j.val < config.logKRam - 5, (1 - r (Fin.castAdd _ j)) := by
  have high (i : Fin config.logT) : ¬ config.logKRam + i.val < config.logKRam - 5 := by omega
  rw [MemberWindow.idleScale, ← Finset.univ_inter (MemberWindow.idle _), ← Finset.prod_ite_mem,
    Fin.prod_univ_add, Finset.prod_filter]
  simp only [ReadMember.mem_idle_registers, Fin.val_castAdd, Fin.val_natAdd, high, ite_false,
    Finset.prod_const_one, mul_one]

/-- The output check's idle factor is `s_O = ∏_{i < t} (1 − (r₄)_i)`. -/
theorem ReadMember.idleScale_output (r : Fin (config.logKRam + config.logT) → F128) :
    (ReadMember.window config .output).idleScale r =
      ∏ i, (1 - r (Fin.natAdd config.logKRam i)) := by
  have low (i : Fin config.logKRam) : ¬ config.logKRam ≤ i.val := by omega
  rw [MemberWindow.idleScale, ← Finset.univ_inter (MemberWindow.idle _), ← Finset.prod_ite_mem,
    Fin.prod_univ_add]
  simp only [ReadMember.mem_idle_output, Fin.val_castAdd, Fin.val_natAdd, low, ite_false,
    Nat.le_add_right, ite_true, Finset.prod_const_one, one_mul]

/-- The RAM member is never idle. -/
theorem ReadMember.idleScale_ram (r : Fin (config.logKRam + config.logT) → F128) :
    (ReadMember.window config .ram).idleScale r = 1 :=
  Finset.prod_eq_one fun j hj => ((ReadMember.window config .ram).mem_idle.mp hj j rfl).elim

end Batch

/-- **A value record is its seven values.** Two records of the seven values that `memory.read`
sends are equal exactly when the three value claims `registersVal`, `ramVal`, `ramFinal` and the
four access claims `rs1Ra`, `rs2Ra`, `rdWa`, `ramRa` agree. -/
theorem readValues_eq_iff (v w : ReadValues) :
    v = w ↔ (v.registersVal = w.registersVal ∧ v.ramVal = w.ramVal ∧ v.ramFinal = w.ramFinal) ∧
      v.rs1Ra = w.rs1Ra ∧ v.rs2Ra = w.rs2Ra ∧ v.rdWa = w.rdWa ∧ v.ramRa = w.ramRa := by
  cases v
  cases w
  simp only [Verifier.Stages.Memory.Read.Values.mk.injEq]
  exact ⟨fun ⟨h₁, h₂, h₃, h₄, h₅, h₆, h₇⟩ => ⟨⟨h₄, h₆, h₇⟩, h₁, h₂, h₃, h₅⟩,
    fun ⟨⟨h₄, h₆, h₇⟩, h₁, h₂, h₃, h₅⟩ => ⟨h₁, h₂, h₃, h₄, h₅, h₆, h₇⟩⟩

/-! ## The stage -/

section Block

variable {O : OracleBundle} (admitted : Admitted) (bitsOf : O.Data → BitTable admitted)

/-- **The draw of `(τ, γ, γ_p)`**, from the six input claims `InputHolds` to the claims after the
draws `ReadSumsHold`, with the mirror claim `RamMirrorRestricted` beside them, which the draw
does not touch. The prover sends nothing and the verifier checks nothing. From false input
claims the draw makes the claims after the draws true with probability at most `a / |F|`. -/
def readDraw : Stage O (InputStatement admitted)
    (WithValue (InputStatement admitted) (ReadDraws (ReadConfig.native admitted))) :=
  drawStage (ReadDraws (ReadConfig.native admitted))
    (fun x d => InputHolds admitted x (bitsOf d) ∧ RamMirrorRestricted (ReadConfig.native admitted)
      (readRamChunks _) x.r₃ (bitsOf d))
    (fun x d => ReadSumsHold (ReadConfig.native admitted) x (bitsOf d) ∧ RamMirrorRestricted
      (ReadConfig.native admitted) (readRamChunks _) x.claims.r₃ (bitsOf d))
    ((ReadConfig.native admitted).logKRam / Fintype.card F128)

/-- **`memory.read`**, from the six input claims `InputHolds` and the claim that the mirror
residuals at `r₃` of the RAM chunks that Rust tests are zero (`RamMirrorRestricted`) to the claims
that the seven sent values are the openings of the module docstring (`outputLanguage`) and that
the residuals vanish at `r₃` and the slices of `a_ram` (`RamMirrorPending`). With `e = eq(r₃, r₄)`
and the idle factors `s_R`, `s_O` of the module docstring:

1. The verifier draws `τ ∈ Fᵃ`, `γ = (γ₀, γ₁, γ₂)` and `γ_p` (`readDraw`).
2. It draws the batching coefficients `(β_R, β_M, β_O) = (β .registers, β .ram, β .output)`.
3. The `a + t` rounds of degree three run from the combined claim
   `β_R (γ₀ rs1 + γ₁ rs2 + γ₂ rdPre) + β_M ramRead` (the output check's claim is `0`). In each
   the prover sends a round polynomial `gᵢ` and the verifier checks `gᵢ(0) + gᵢ(1) = targetᵢ`,
   where the target is the combined claim in round 0 and `gᵢ₋₁(rᵢ₋₁)` after it, and draws `rᵢ`;
   the challenges are the point `(a_ram, r₄)` and the last target is the final
   value `v'`.
4. The prover sends `rs1Ra, rs2Ra, rdWa, registersVal, ramRa, ramVal, ramFinal`.
5. The verifier checks `v' = β_R s_R e (γ₀ rs1Ra + γ₁ rs2Ra + γ₂ rdWa) registersVal +
   β_M e ramRa ramVal + β_O s_O eq(τ, a_ram) IoMask(a_ram) (ramFinal + ValIo(a_ram, p))`.
6. It outputs the claims that the seven values are the openings at their points, and `r₃`.

The mirror claim adds no message and no check. `memoryReadStage_pre` and `memoryReadStage_post`
state the input and output claims; the error is `memoryReadStage_errBound`. -/
def memoryReadStage : Stage O (InputStatement admitted)
    (ReadStageOutput (ReadConfig.native admitted)) :=
  (readDraw admitted bitsOf).seq ((readBatch (ReadConfig.native admitted) bitsOf).stageWithSide
    (readMirror (ReadConfig.native admitted) bitsOf)) id

/-- **The input claims of `memory.read`**: the six input claims hold (`InputHolds`) and the mirror
residuals at `r₃` of the RAM chunks that Rust tests are zero (`RamMirrorRestricted`). -/
theorem memoryReadStage_pre (x : InputStatement admitted) (d : O.Data) :
    (memoryReadStage admitted bitsOf).Pre x d ↔
      InputHolds admitted x (bitsOf d) ∧
        RamMirrorRestricted (ReadConfig.native admitted) (readRamChunks _) x.r₃ (bitsOf d) :=
  Iff.rfl

/-- **The output claims of `memory.read`**: the seven sent values are the true openings at their
points (`outputLanguage`) and the mirror residuals vanish at `r₃` and the slices of `a_ram`
(`RamMirrorPending`). -/
theorem memoryReadStage_post (y : ReadStageOutput (ReadConfig.native admitted)) (d : O.Data) :
    (memoryReadStage admitted bitsOf).Post y d ↔
      (y.openings, bitsOf d) ∈ outputLanguage admitted ∧
        RamMirrorPending (ReadConfig.native admitted) (readRamChunks _) y.r₃ y.openings.aRam
          (bitsOf d) :=
  Iff.rfl

/-- **The error of `memory.read`** is `(4a + 3t + 1) / |F|`: `a / |F|` at `(τ, γ, γ_p)`, `1 / |F|`
at `β` and `3 / |F|` at each of the `a + t` rounds of degree three. -/
theorem memoryReadStage_errBound : (memoryReadStage admitted bitsOf).errBound =
    (4 * (ReadConfig.native admitted).logKRam + 3 * admitted.logT + 1 : ℝ≥0∞) /
      Fintype.card F128 := by
  have q : (Fintype.card F128 : NNReal) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
  have degree (j) : (readBatch (ReadConfig.native admitted) bitsOf).degree j = 3 := rfl
  have rounds : (readBatch (ReadConfig.native admitted) bitsOf).rounds =
      (ReadConfig.native admitted).logKRam + admitted.logT := rfl
  simp only [memoryReadStage, Stage.seq, readDraw, drawStage, Batch.stageWithSide,
    BatchSpec.errBound, degree, Finset.sum_const, Finset.card_univ, Fintype.card_fin, rounds,
    nsmul_eq_mul, Nat.cast_ofNat, ENNReal.coe_div q]
  push_cast [div_eq_mul_inv]
  ring

/-- **The block of `memory.read`**: the draw of `(τ, γ, γ_p)`, then the batch. -/
def memoryRead : Choreo.OracleScript (InputStatement admitted) O
    (ReadStageOutput (ReadConfig.native admitted)) O
    (memoryReadStage admitted bitsOf).spec Unit Unit :=
  protocol
    input x
    run drawn ← fun _ => (readDraw admitted bitsOf).script x
    run y, oracles o ← fun _ => (readBatch (ReadConfig.native admitted) bitsOf).stage.script drawn
    output y, oracles o

/-- **The block is the script of the stage**, by definition. -/
theorem memoryRead_eq_script :
    memoryRead admitted bitsOf = (memoryReadStage admitted bitsOf).script :=
  rfl

/-- **The transcript of `memory.read`**, in transcript order: the draws `τ`, `γ`, `γ_p`, the
batching coefficients `β`, the rounds and the seven sent values. -/
def readTranscript (τ : Fin (ReadConfig.native admitted).logKRam → F128) (γ : Fin 3 → F128)
    (γp : F128) (β : ReadMember → F128)
    (rounds : OracleTranscript (readBatch (ReadConfig.native admitted) bitsOf).roundsSpec)
    (sent : ReadValues) : OracleTranscript (memoryReadStage admitted bitsOf).spec :=
  (readDraw admitted bitsOf).seqTranscript (input := id)
    (readBatch (ReadConfig.native admitted) bitsOf).stage ⟨⟨τ, γ, γp⟩, ⟨⟩⟩
    ((readBatch (ReadConfig.native admitted) bitsOf).transcript β rounds sent)

/-- **The verifier's checks**, in transcript order (steps 1-6 of `memoryReadStage`). On the draws
`τ`, `γ`, `γ_p` and `β`, the rounds and the sent values, the verifier makes the round checks of
the decoded rounds from the combined claim, which give `(a_ram, r₄)` and `v'`, then the terminal
check, and outputs the sent values as the openings at their points, with `r₃`. The round checks
pass on every transcript (`roundChecks_decodeRounds`), so the terminal check is the test.
`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::verify_stream` (lines 353-405) -/
theorem eval_memoryRead (x : InputStatement admitted) (d : O.Data)
    (τ : Fin (ReadConfig.native admitted).logKRam → F128) (γ : Fin 3 → F128) (γp : F128)
    (β : ReadMember → F128)
    (rounds : OracleTranscript (readBatch (ReadConfig.native admitted) bitsOf).roundsSpec)
    (sent : ReadValues) :
    (memoryRead admitted bitsOf x).eval d (readTranscript admitted bitsOf τ γ γp β rounds sent) =
      let B := readBatch (ReadConfig.native admitted) bitsOf
      let claim := β .registers * (γ 0 * x.rs1Value + γ 1 * x.rs2Value + γ 2 * x.rdPreValue) +
        β .ram * x.ramReadValue
      let tr := B.decode claim rounds
      let r := B.point tr
      let v' := B.finalValue claim tr
      let a := (ReadConfig.native admitted).logKRam
      let aRam : Fin a → F128 := fun i => r (Fin.castAdd admitted.logT i)
      let r₄ := fun i => r (Fin.natAdd a i)
      let e := eq x.r₃ r₄
      let s_R := ∏ j : Fin a with j.val < a - 5, (1 - aRam j)
      let s_O := ∏ i, (1 - r₄ i)
      (B.roundChecks claim tr ++
          [⟨"terminal", decide (v' = β .registers * s_R * (e *
              (γ 0 * sent.rs1Ra + γ 1 * sent.rs2Ra + γ 2 * sent.rdWa) * sent.registersVal) +
            β .ram * (e * sent.ramRa * sent.ramVal) +
            β .output * s_O * (eq τ aRam *
              mleAt aRam (Tables.ioMask admitted.widths admitted.pub) * (sent.ramFinal +
                twoPartValue aRam x.p (Tables.valIo admitted.widths admitted.pub))))⟩],
        ⟨⟨x.p, aRam, r₄, γp, sent⟩, x.r₃⟩, d) := by
  have split (f : (readBatch (ReadConfig.native admitted) bitsOf).Member → F128) :
      ∑ m, f m = f .registers + f .ram + f .output :=
    ReadMember.sum_univ f
  rw [memoryRead_eq_script]
  dsimp -zeta only [memoryReadStage, readDraw, readTranscript]
  refine (eval_drawStage_seq (readBatch (ReadConfig.native admitted) bitsOf) _ x d
    (ReadDraws.mk τ γ γp) β rounds sent).trans ?_
  have output (y) : (readBatch (ReadConfig.native admitted) bitsOf).claim y .output = 0 := rfl
  simp only [BatchSpec.Terminal, BatchSpec.residual, BatchSpec.combinedClaim, BatchSpec.expected,
    split, output, show (readBatch (ReadConfig.native admitted) bitsOf).deferred = none from rfl,
    reduceCtorEq, ite_false, ne_eq, not_true_eq_false, false_or, Option.map_none, mul_zero,
    add_zero]
  erw [ReadMember.idleScale_registers, ReadMember.idleScale_ram, ReadMember.idleScale_output]
  rw [mul_one]
  rfl

end Block

end BinaryJoltQed.Piop.Stages
