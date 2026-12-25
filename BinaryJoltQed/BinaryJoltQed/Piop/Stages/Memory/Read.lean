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
* for each RAM chunk `c`, the one-hot mirror residual of the chunk with its cycle variables set
  to `r₃` is the zero polynomial in the digit variables of the chunk (`RamMirrorRestricted`).

The block `memoryRead` is the draw `readDraw` of `τ ∈ Fᵃ`, `γ = (γ₀, γ₁, γ₂)` and `γ_p`, followed
by the batch `readBatch` of three members over `a + t` rounds of degree three. Round `j < a` binds
address bit `j` and round `a + i` binds cycle bit `i`, each least significant first, so the batch
point is `(a_ram, r₄)` and the top five address coordinates, `a_reg = (a_ram)_{a−5..a−1}`, are
bound in rounds `a − 5` to `a − 1`. The members and their idle factors (`Batch.lean`) are:

* registers read checking, on rounds `a − 5` to `a + t − 1`, `s_R = ∏_{j < a−5} (1 − (a_ram)_j)`;
* RAM read checking, on all rounds, `s_M = 1`;
* the RAM output check, on rounds `0` to `a − 1`, `s_O = ∏_{i < t} (1 − (r₄)_i)`.

The output claims (`Memory.Read.outputLanguage`) say that the seven sent values are openings at
five points: `rs1Ra = Rs1Ra(a_reg, r₄)`, `rs2Ra = Rs2Ra(a_reg, r₄)`, `rdWa = RdWa(a_reg, r₄)`,
`registersVal = RegVal(a_reg, p, r₄)`, `ramRa = RamRa(a_ram, r₄)`,
`ramVal = RamVal_{γ_p}(a_ram, p, r₄)` and `ramFinal = RamFinal(a_ram, p)`. Here `RamVal_{γ_p}` is
the RAM state with the protection term of `γ_p` (`Tables.protectedRamVal`), which is why the
output keeps `γ_p`. The address rounds also draw the digit variables of the RAM chunks, so they
finish the mirror claim as a side family of the batch (`readMirror`, `Memory/Mirror.lean`): the
last output claim is that each residual vanishes at `r₃` and the slice of `a_ram` for the chunk
(`RamMirrorPending`), which `reduce.cycles` consumes. The output keeps `r₃` for it.

This file covers RV64I with a public program: no continuation, register pairs, ports or private
inputs.

## Main definitions

* `ReadDraws`, `ReadPoint`, `ReadMember`: the challenges drawn before the batch, the batch point
  and the three members.
* `ReadMember.window`, `ReadMember.factors`: each member's rounds and its three factor tables.
* `ReadSumsHold`: the claims after the draws, that each member's claim is its sum over the cube.
* `readDraw`: the draw; `readBatch`: the batch; `readMirror`: the mirror claim on the batch.
* `memoryReadStage`: the stage, with its steps and its error.
* `memoryRead`: the stage's block; `readTranscript`: its transcript.

## Main statements

* `memoryRead_eq_seq`: the block is the script of the stage, by `rfl`.
* `eval_memoryRead`: the verifier's checks on a full transcript, in transcript order.

`Memory/ReadCert.lean` certifies the stage (`memoryRead_cert`).

## Implementation notes

Here `γ 0`, `γ 1`, `γ 2` are Rust's `rs1`, `rs2`, `rd` coefficients, in draw order; the older
library writes them `γ_1, γ_2, γ_3`. Rust draws `τ`, `γ` and `γ_p` in three phases; here they
are one draw of a triple. Apart from the grinding nonces, which this model omits, no prover
message falls between the three draws, and a uniform triple has the distribution of three
uniform draws. `from_upstream` rejects read claims that do not share one bit point and one cycle
point; `ReadInput` holds one `p` and one `r₃`, which absorbs that check. Rust's result also
carries `protection_weight = γ_p C̃(a_ram)` and the output check's evaluation of the public
inputs, both functions of the output claims and the public program.

## References

* `sections/04_piop.tex`, batch 3, as in `Memory.Read.protocol`.
* `crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::verify_stream` (lines 394-474):
  `from_upstream` draws `τ` (lines 300-307), `finish_read` draws `γ` (lines 124-126) and
  `RamProtection::draw` draws `γ_p` (lines 187-188); `RamProtection::output` (lines 234-251).
* `crates/binary-jolt-verifier/src/stages/memory/read/mod.rs::MemoryReadBatchSumchecks`
  (lines 25-32), the batch.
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
`crates/binary-jolt-verifier/src/proof.rs::point_offset` (lines 261-268),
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
`bits`, the bit point `p`, the cycle point `r₃` and the draws: for the registers
`lowAddressZero · eq(r₃, j)`, `γ₀ Rs1Ra + γ₁ Rs2Ra + γ₂ RdWa` and `RegVal(p)`; for the RAM
`eq(r₃, j)`, `RamRa` and `RamVal_{γ_p}(p)`; for the output check `eq(τ, k) · cycleZero`, `IoMask`
and `RamFinal(p) + ValIo(p)`. -/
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
  /-- `Σ_k eq(τ, k) IoMask(k) (RamFinal(k, p) + ValIo(k, p)) = 0`. -/
  output : mleAt x.value.τ (outputResidual config bits x.claims.p) = 0

/-! ## The batch -/

variable {O : OracleBundle} (bitsOf : O.Data → ReadBits config)

/-- **The memory read batch**, over the `a + t` rounds of degree three, on the windows
`ReadMember.window`. The members' claims are `γ₀ rs1 + γ₁ rs2 + γ₂ rdPre`, `ramRead` and `0`, and
their polynomials are the products of their factor tables (`ReadMember.factors`) on their
windows. With `e = eq(r₃, r₄)`, the terms at the sent values `v` are
`e (γ₀ v.rs1Ra + γ₁ v.rs2Ra + γ₂ v.rdWa) v.registersVal`, `e v.ramRa v.ramVal` and
`eq(τ, a_ram) IoMask(a_ram) (v.ramFinal + ValIo(a_ram, p))`. The honest prover sends the openings
of the module docstring (`trueValues`), and the output claims say that `v` are those openings.
`crates/binary-jolt-verifier/src/stages/memory/read/mod.rs::MemoryReadBatchSumchecks`
(lines 25-32); the terms, `derive_output_term` in `registers_read_checking.rs` (line 168),
`ram_read_checking.rs` (line 194) and `ram_output_check.rs` (line 134) of the same folder -/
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

/-- **The mirror claim as a side family of the batch**, one polynomial per RAM chunk
(`readMirrorPoly`): the input claim is `RamMirrorRestricted` at `r₃`, the output claim is
`RamMirrorPending` at `r₃` and `a_ram`. The degree, at most two in each round, is within the
batch's degree three. -/
def readMirror : (readBatch config bitsOf).Side (Fin config.widths.ram.length) where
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

/-- **The expected final value** at the batch point `r` is `β_R s_R t_R + β_M t_M + β_O s_O t_O`,
with the idle factors `s_R`, `s_O` and the members' terms `t_m` at the sent values `v`. -/
theorem readBatch_expected (x : WithValue (ReadInput config) (ReadDraws config))
    (r : Fin (readBatch config bitsOf).rounds → F128) (β : ReadMember → F128) (v : ReadValues) :
    let B := readBatch config bitsOf
    B.expected x r β v =
      β .registers * (∏ j : Fin config.logKRam with j.val < config.logKRam - 5,
          (1 - r (Fin.castAdd config.logT j))) * B.term x (B.points x r) v .registers +
        β .ram * B.term x (B.points x r) v .ram +
        β .output * (∏ i, (1 - r (Fin.natAdd config.logKRam i))) *
          B.term x (B.points x r) v .output := by
  intro B
  have split (f : B.Member → F128) : ∑ m, f m = f .registers + f .ram + f .output :=
    ReadMember.sum_univ f
  simp only [BatchSpec.expected, split, show B.deferred = none from rfl, reduceCtorEq, ite_false]
  erw [ReadMember.idleScale_registers, ReadMember.idleScale_ram, ReadMember.idleScale_output]
  rw [mul_one]

end Batch

/-! ## The stage -/

section Block

variable {O : OracleBundle} (admitted : Admitted) (bitsOf : O.Data → BitTable admitted)

/-- **The draw of `(τ, γ, γ_p)`**, from the six input claims `InputHolds` to the claims after the
draws `ReadSumsHold`, with the mirror claim `RamMirrorRestricted` beside them, which the draw
does not touch. From false input claims it makes them true with probability at most `a / |F|`. -/
def readDraw : Stage O (InputStatement admitted)
    (WithValue (InputStatement admitted) (ReadDraws (ReadConfig.native admitted))) :=
  drawStage (ReadDraws (ReadConfig.native admitted))
    (fun x d => InputHolds admitted x (bitsOf d) ∧ RamMirrorRestricted (ReadConfig.native admitted)
      (readRamChunks _) x.r₃ (bitsOf d))
    (fun x d => ReadSumsHold (ReadConfig.native admitted) x (bitsOf d) ∧ RamMirrorRestricted
      (ReadConfig.native admitted) (readRamChunks _) x.claims.r₃ (bitsOf d))
    ((ReadConfig.native admitted).logKRam / Fintype.card F128)

/-- **`memory.read`**, from the six input claims `InputHolds` and the claim that the mirror
residuals of the RAM chunks at `r₃` are zero (`RamMirrorRestricted`) to the claims that the seven
sent values are the openings of the module docstring (`outputLanguage`) and that the residuals
vanish at `r₃` and the slices of `a_ram` (`RamMirrorPending`). With `e = eq(r₃, r₄)` and the idle
factors `s_R`, `s_O` of the module docstring:

1. The verifier draws `τ ∈ Fᵃ`, `γ = (γ₀, γ₁, γ₂)` and `γ_p` (`readDraw`).
2. It draws the batching coefficients `(β_R, β_M, β_O) = (β .registers, β .ram, β .output)`.
3. The `a + t` rounds of degree three run from the combined claim
   `β_R (γ₀ rs1 + γ₁ rs2 + γ₂ rdPre) + β_M ramRead` (the output check's claim is `0`). In each
   the prover sends a round polynomial `gᵢ` and the verifier checks `gᵢ(0) + gᵢ(1) = targetᵢ`
   and draws `rᵢ`; the challenges are the point `(a_ram, r₄)` and the last target is the final
   value `v'`.
4. The prover sends `rs1Ra, rs2Ra, rdWa, registersVal, ramRa, ramVal, ramFinal`.
5. The verifier checks `v' = β_R s_R e (γ₀ rs1Ra + γ₁ rs2Ra + γ₂ rdWa) registersVal +
   β_M e ramRa ramVal + β_O s_O eq(τ, a_ram) IoMask(a_ram) (ramFinal + ValIo(a_ram, p))`.
6. It outputs the claims that the seven values are the openings at their points, and `r₃`.

The mirror claim adds no message and no check. The error is `a / |F|` at `(τ, γ, γ_p)`, `1 / |F|`
at `β` and `3 / |F|` at each of the `a + t` rounds: in total `(4a + 3t + 1) / |F|`. -/
def memoryReadStage : Stage O (InputStatement admitted)
    (ReadStageOutput (ReadConfig.native admitted)) :=
  (readDraw admitted bitsOf).seq ((readBatch (ReadConfig.native admitted) bitsOf).stageWithSide
    (readMirror (ReadConfig.native admitted) bitsOf)) id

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
theorem memoryRead_eq_seq : memoryRead admitted bitsOf = (memoryReadStage admitted bitsOf).script :=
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
`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::verify_stream` (lines 394-474) -/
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
  rw [memoryRead_eq_seq]
  dsimp -zeta only [memoryReadStage, readDraw, readTranscript]
  refine (eval_drawThenBatch (readBatch (ReadConfig.native admitted) bitsOf) _ x d
    (ReadDraws.mk τ γ γp) β rounds sent).trans ?_
  have output (y) : (readBatch (ReadConfig.native admitted) bitsOf).claim y .output = 0 := rfl
  simp only [BatchSpec.Terminal, BatchSpec.residual, BatchSpec.combinedClaim, readBatch_expected,
    split, output, show (readBatch (ReadConfig.native admitted) bitsOf).deferred = none from rfl,
    ne_eq, not_true_eq_false, false_or, Option.map_none, mul_zero, add_zero]
  rfl

end Block

end BinaryJoltQed.Piop.Stages
