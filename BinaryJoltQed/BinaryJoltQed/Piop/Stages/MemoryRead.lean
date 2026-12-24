import BinaryJoltQed.Piop.Stages.BatchCert
import BinaryJoltQed.Piop.Stages.WindowTable
import BinaryJoltQed.Piop.Memory.Read.Proofs.MemberClaims
import BinaryJoltQed.Piop.Memory.Read.Proofs.DrawBounds

/-!
# The memory read stage of RV64I with a public program

This file writes the memory read stage of the executable RV64I verifier over the stage layer, for
a public program without continuations, register pairs, ports or private inputs.
It is the first compiled block that runs a draw stage before a batch:

```
protocol
  input x
  run drawn ← fun _ => (readDraw admitted bitsOf).script x
  run y, oracles o ← fun _ => (readBatch (ReadConfig.native admitted) bitsOf).stage.script drawn
  output y, oracles o
```

The input claims (`ReadInput`) are the four read values `rs1`, `rs2`, `rdPre` and `ramRead` at
the bit point `p` and the cycle point `r₃`.
The draw stage `readDraw` draws the output-check point `τ`, the register-read coefficients
`γ₀, γ₁, γ₂` and the protection coefficient `γ_p` (`ReadDraws`).
The batch `readBatch` runs three members over the `a + t` rounds of the address and cycle
variables, with `a = log K_ram` and `t = log T`.
* Registers read checking, from the claim `γ₀ rs1 + γ₁ rs2 + γ₂ rdPre`, on the top five address
  rounds and the `t` cycle rounds.
* RAM read checking, from the claim `ramRead`, on all rounds.
* The RAM output check, from the claim `0`, on the `a` address rounds.

The prover then sends the seven values of `ReadValues` in wire order, and the output claims
(`ReadOutput`) say that they are the true openings at the batch point `(a_ram, r₄)`.

## Main definitions

* `ReadDraws`, `ReadPoint`, `ReadMember`: the challenges drawn before the batch, the batch point
  and the three members.
* `ReadSumsHold`: the claims after the draws, that each member's claim is its sum over the cube.
* `readDraw`: the draw stage, from the input claims `InputHolds` to `ReadSumsHold`.
* `readBatch`: the batch, from `ReadSumsHold` to the true openings.
* `memoryRead`: the block, the draw stage followed by the batch.

## Main statements

* `memoryRead_eq_bind`: the block is the draw stage bound to the batch, by `rfl`.
* `readBatch_expected`: the batch's expected final value is `terminalClaim` of `Memory.Read`,
  since the idle factors of the registers member and the output check are the registers and
  output scales (`ReadMember.idleScale_registers`, `ReadMember.idleScale_output`).
* `eval_memoryRead`: the verifier's checks on a full transcript, in transcript order, with the
  terminal check written as `terminalClaim` in the seven sent values.

## Implementation notes

The three challenges form one draw, the triple `(τ, γ, γ_p)` in transcript order.
The soundness error of `γ`, which the verifier draws before the batch to combine the three
register reads into one claim, belongs to the draw stage and not to the batch.
The batch's input claims are the claims after the draw (`ReadSumsHold`), since
`Batch.MemberFacts.pre_of_claim` asks that they follow from the members' sums alone, and those
sums read `γ`.

Each member is the product of the multilinear extensions of its three factor tables
(`memberFactors`), read on its window (`MemberWindow.tableProduct`).
The tables are those of `Piop.Memory.Read.Defs`, on the cube of all `a + t` rounds.

## References

* `crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::verify_stream` (lines 353-405),
  which runs the stage: `from_upstream` (lines 263-346) draws `τ`, `finish_read` (lines 123-151)
  draws `γ`, and `RamProtection::draw` (lines 162-220) draws `γ_p`.
* `crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::Prepared` (lines 583-744), the
  batch.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive Interaction OracleComp PFunctor FreeM
open Sumcheck (sumcheckChallenges sumcheckTarget)
open BinaryJoltQed.Protocol BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Verifier (Admitted)
open BinaryJoltQed.Protocol.EvalContext (mleAt)
open BinaryJoltQed.Piop.Memory.Read hiding readBatch
open scoped ENNReal Interactive.Choreo.ProtocolNotation

section Batch

variable (config : ReadConfig)

/-! ## The draws, the point and the members -/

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

/-- The index of a member in `memberFactors`. -/
def ReadMember.index : ReadMember → Fin 3
  | .registers => 0
  | .ram => 1
  | .output => 2

/-- **The rounds in which each member is bound.** The registers member reads only the top five
address coordinates, so it is bound in rounds `a − 5` to `a + t`; the RAM member is bound in all
rounds, and the output check in the `a` address rounds.
`crates/binary-jolt-verifier/src/proof.rs::point_offset` (lines 261-268),
`crates/binary-jolt-verifier/src/stages/memory/read/ram_output_check.rs::point_offset`
(lines 195-203) -/
def ReadMember.window : ReadMember → MemberWindow (config.logKRam + config.logT)
  | .registers => .range (config.logKRam - 5) (5 + config.logT)
      (by have : 5 ≤ config.logKRam := config.ramBound; omega)
  | .ram => .full
  | .output => .range 0 config.logKRam (by omega)

/-! ## The claims after the draws -/

/-- **The claims after the draws** hold for the witness `bits`: each member's claim is its sum
over the cube. The registers claim `γ₀ rs1 + γ₁ rs2 + γ₂ rdPre` is the same combination of the
extensions `Rs1~(p, r₃)`, `Rs2~(p, r₃)` and `RdPre~(p, r₃)`, the RAM claim `ramRead` is
`RamRead~(p, r₃) + γ_p P~(p, r₃)` with `P` the protected-write residual, and the output residual
vanishes at `τ`. -/
structure ReadSumsHold (x : WithValue (ReadInput config) (ReadDraws config))
    (bits : ReadBits config) : Prop where
  /-- `γ₀ rs1 + γ₁ rs2 + γ₂ rdPre = γ₀ Rs1~(p, r₃) + γ₁ Rs2~(p, r₃) + γ₂ RdPre~(p, r₃)`. -/
  registers : x.value.γ 0 * x.claims.rs1Value + x.value.γ 1 * x.claims.rs2Value +
      x.value.γ 2 * x.claims.rdPreValue =
    x.value.γ 0 * twoPartValue x.claims.p x.claims.r₃
        (Tables.rs1 config.widths (readFieldTable bits) config.pub) +
      x.value.γ 1 * twoPartValue x.claims.p x.claims.r₃
        (Tables.rs2 config.widths (readFieldTable bits) config.pub) +
      x.value.γ 2 * twoPartValue x.claims.p x.claims.r₃
        (Tables.rdPre config.widths (readFieldTable bits) config.pub)
  /-- `ramRead = RamRead~(p, r₃) + γ_p P~(p, r₃)`. -/
  ram : x.claims.ramReadValue =
    twoPartValue x.claims.p x.claims.r₃
        (Tables.ramRead config.widths (readFieldTable bits) config.pub) +
      x.value.γp * twoPartValue x.claims.p x.claims.r₃ (protectedResidual config bits)
  /-- `Σ_k eq(τ, k) IoMask(k) (RamFinal~(k, p) + ValIo~(k, p)) = 0`. -/
  output : mleAt x.value.τ (outputResidual config bits x.claims.p) = 0

/-! ## The batch -/

variable {O : OracleBundle} (bitsOf : O.Data → ReadBits config)

/-- **The memory read batch**, over the `a + t` rounds of degree three.
The members' claims are `γ₀ rs1 + γ₁ rs2 + γ₂ rdPre`, `ramRead` and `0`.
The prover sends the seven values `v` of `ReadValues`, and with `e = eq(r₃, r₄)` the members'
terms are `e (γ₀ v.rs1Ra + γ₁ v.rs2Ra + γ₂ v.rdWa) v.registersVal`, `e v.ramRa v.ramVal` and
`eq(τ, a_ram) IoMask~(a_ram) (v.ramFinal + ValIo~(a_ram, p))`.
The output claims say that `v` are the true openings (`trueValues`) at `(a_ram, r₄)`, which is
`outputLanguage`.
`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::Prepared` (lines 583-744) -/
def readBatch :
    Batch O (WithValue (ReadInput config) (ReadDraws config)) (ReadOutput config) where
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
    | .registers => Protocol.eq x.claims.r₃ point.r₄ *
        (x.value.γ 0 * v.rs1Ra + x.value.γ 1 * v.rs2Ra + x.value.γ 2 * v.rdWa) * v.registersVal
    | .ram => Protocol.eq x.claims.r₃ point.r₄ * v.ramRa * v.ramVal
    | .output => Protocol.eq x.value.τ point.aRam *
        mleAt point.aRam (Tables.ioMask config.widths config.pub) *
        (v.ramFinal + twoPartValue point.aRam x.claims.p (Tables.valIo config.widths config.pub))
  makeOutput x point _ v _ := ⟨x.claims.p, point.aRam, point.r₄, x.value.γp, v⟩
  summand x d m := (ReadMember.window config m).tableProduct
    (memberFactors config (bitsOf d) x.claims.p x.claims.r₃ x.value.τ x.value.γ x.value.γp m.index)
  honestSent x point d := trueValues config (bitsOf d) x.claims.p x.value.γp point.aRam point.r₄
  Pre x d := ReadSumsHold config x (bitsOf d)
  Post y d := y.values = trueValues config (bitsOf d) y.p y.γp y.aRam y.r₄

/-! ## The terminal check -/

omit bitsOf in
/-- The registers member is idle in the low `a − 5` address rounds. -/
theorem ReadMember.mem_idle_registers {j : Fin (config.logKRam + config.logT)} :
    j ∈ (ReadMember.window config .registers).idle ↔ j.val < config.logKRam - 5 := by
  have : 5 ≤ config.logKRam := config.ramBound
  rw [MemberWindow.mem_idle]
  refine ⟨fun h => by_contra fun hj => h ⟨j.val - (config.logKRam - 5), ?_⟩ ?_, ?_⟩
  · change _ < 5 + config.logT
    omega
  · exact Fin.ext (by simp only [ReadMember.window, MemberWindow.range]; omega)
  · intro hj k he
    have := congrArg Fin.val he
    simp only [ReadMember.window, MemberWindow.range] at this
    omega

omit bitsOf in
/-- The output check is idle in the `t` cycle rounds. -/
theorem ReadMember.mem_idle_output {j : Fin (config.logKRam + config.logT)} :
    j ∈ (ReadMember.window config .output).idle ↔ config.logKRam ≤ j.val := by
  rw [MemberWindow.mem_idle]
  refine ⟨fun h => by_contra fun hj => h ⟨j.val, by change _ < config.logKRam; omega⟩ ?_, ?_⟩
  · exact Fin.ext (by simp only [ReadMember.window, MemberWindow.range]; omega)
  · intro hj k he
    have := congrArg Fin.val he
    have := k.isLt
    simp only [ReadMember.window, MemberWindow.range] at *
    omega

omit bitsOf in
/-- The registers member's idle factor is the registers scale `∏_{j < a−5} (1 + (a_ram)_j)`. -/
theorem ReadMember.idleScale_registers (r : Fin (config.logKRam + config.logT) → F128) :
    (ReadMember.window config .registers).idleScale r =
      registerPlacementWeight (config := config) fun i => r (Fin.castAdd config.logT i) := by
  have high (i : Fin config.logT) : ¬ config.logKRam + i.val < config.logKRam - 5 := by omega
  rw [MemberWindow.idleScale, ← Finset.univ_inter (MemberWindow.idle _), ← Finset.prod_ite_mem,
    Fin.prod_univ_add]
  simp only [ReadMember.mem_idle_registers, Fin.val_castAdd, Fin.val_natAdd, high, ite_false,
    Finset.prod_const_one, mul_one, CharTwo.sub_eq_add, registerPlacementWeight]

omit bitsOf in
/-- The output check's idle factor is the output scale `∏_i (1 + (r₄)_i)`. -/
theorem ReadMember.idleScale_output (r : Fin (config.logKRam + config.logT) → F128) :
    (ReadMember.window config .output).idleScale r =
      outputPlacementWeight (config := config) fun i => r (Fin.natAdd config.logKRam i) := by
  rw [MemberWindow.idleScale, ← Finset.univ_inter (MemberWindow.idle _), ← Finset.prod_ite_mem,
    Fin.prod_univ_add]
  have low (i : Fin config.logKRam) : ¬ config.logKRam ≤ i.val := by omega
  simp only [ReadMember.mem_idle_output, Fin.val_castAdd, Fin.val_natAdd, low, ite_false,
    Nat.le_add_right, ite_true, Finset.prod_const_one, one_mul, CharTwo.sub_eq_add,
    outputPlacementWeight]

omit bitsOf in
/-- The RAM member is never idle. -/
theorem ReadMember.idleScale_ram (r : Fin (config.logKRam + config.logT) → F128) :
    (ReadMember.window config .ram).idleScale r = 1 := by
  exact Finset.prod_eq_one fun j hj => ((ReadMember.window config .ram).mem_idle.mp hj j rfl).elim

/-- **The expected final value is the terminal claim** of `Memory.Read`: with the coefficients
`β` of the members, `terminalClaim` at the batch point `(a_ram, r₄)` and the sent values. -/
theorem readBatch_expected (x : WithValue (ReadInput config) (ReadDraws config))
    (r : Fin (config.logKRam + config.logT) → F128) (β : ReadMember → F128) (v : ReadValues) :
    (readBatch config bitsOf).expected x r β v =
      terminalClaim config x.claims.p x.claims.r₃ x.value.τ x.value.γ
        ![β .registers, β .ram, β .output] (fun i => r (Fin.castAdd config.logT i))
        (fun i => r (Fin.natAdd config.logKRam i)) v := by
  simp only [BatchSpec.expected, readBatch]
  erw [ReadMember.sum_univ]
  simp only [reduceCtorEq, ite_false, ReadMember.idleScale_registers, ReadMember.idleScale_ram,
    ReadMember.idleScale_output, terminalClaim, Matrix.cons_val_zero, Matrix.cons_val_one,
    Matrix.cons_val_two, Matrix.tail_cons, Matrix.head_cons]
  ring

end Batch

/-! ## The draw stage and the block -/

section Block

variable {O : OracleBundle} (admitted : Admitted) (bitsOf : O.Data → BitTable admitted)

/-- **The draw stage**: the verifier draws `(τ, γ, γ_p)`. From the input claims `InputHolds` it
leads to the claims after the draws `ReadSumsHold`, and from false input claims it makes them
true with probability at most `a / |F|`. -/
def readDraw : Stage O (InputStatement admitted)
    (WithValue (InputStatement admitted) (ReadDraws (ReadConfig.native admitted))) :=
  drawStage (ReadDraws (ReadConfig.native admitted)) (fun x d => InputHolds admitted x (bitsOf d))
    (fun x d => ReadSumsHold (ReadConfig.native admitted) x (bitsOf d))
    ((ReadConfig.native admitted).logKRam / Fintype.card F128)

/-- **The messages and challenges of the block**: the draw, then the batch's. -/
abbrev memoryReadSpec : OracleProtocolSpec :=
  (readDraw admitted bitsOf).spec.append fun _ =>
    (readBatch (ReadConfig.native admitted) bitsOf).stage.specThenOutput

/-- **The memory read block**: the verifier draws `(τ, γ, γ_p)`, and the batch reduces the read
claims to the seven openings at `(a_ram, r₄)`. -/
def memoryRead : Choreo.OracleScript (InputStatement admitted) O (OutputStatement admitted) O
    (memoryReadSpec admitted bitsOf) Unit Unit :=
  protocol
    input x
    run drawn ← fun _ => (readDraw admitted bitsOf).script x
    run y, oracles o ← fun _ => (readBatch (ReadConfig.native admitted) bitsOf).stage.script drawn
    output y, oracles o

/-- **The block is the draw stage bound to the batch**, by definition. -/
theorem memoryRead_eq_bind :
    memoryRead admitted bitsOf = fun x =>
      ((readDraw admitted bitsOf).script x).bind fun drawn =>
        ((readBatch (ReadConfig.native admitted) bitsOf).stage.script drawn).bind fun y =>
          outputLine y :=
  rfl

/-- **The transcript of the block**: the draws `(τ, γ, γ_p)`, then the batch's coefficients `β`,
rounds and sent values. -/
def readTranscript (drawn : ReadDraws (ReadConfig.native admitted)) (β : ReadMember → F128)
    (rounds : OracleTranscript (readBatch (ReadConfig.native admitted) bitsOf).roundsSpec)
    (sent : ReadValues) : OracleTranscript (memoryReadSpec admitted bitsOf) :=
  Generic.Transcript.append _ (fun _ => _) ⟨drawn, ⟨⟩⟩ (Generic.Transcript.append _ (fun _ => _)
    ((readBatch (ReadConfig.native admitted) bitsOf).transcript β rounds sent) ⟨⟩)

/-- **The verifier's checks.** On the draws `(τ, γ, γ_p)`, the coefficients `β`, the rounds and
the seven sent values `v`, the draw checks nothing. The verifier decodes the rounds from the
combined claim `β_R (γ₀ rs1 + γ₁ rs2 + γ₂ rdPre) + β_M ramRead`, makes the round checks, and checks
that the final value `v'` is `terminalClaim` at the batch point `(a_ram, r₄)` and `v`. It outputs
the seven values at `(a_ram, r₄)` and keeps the committed data.
`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::verify_stream` (lines 353-405) -/
theorem eval_memoryRead (x : InputStatement admitted) (d : O.Data)
    (drawn : ReadDraws (ReadConfig.native admitted)) (β : ReadMember → F128)
    (rounds : OracleTranscript (readBatch (ReadConfig.native admitted) bitsOf).roundsSpec)
    (sent : ReadValues) :
    (memoryRead admitted bitsOf x).eval d (readTranscript admitted bitsOf drawn β rounds sent) =
      let B := readBatch (ReadConfig.native admitted) bitsOf
      let tr := B.decodedRounds ⟨x, drawn⟩ β rounds
      let r := sumcheckChallenges F128 B.degreeBound B.rounds tr
      let v' := sumcheckTarget F128 B.degreeBound B.rounds (B.combinedClaim ⟨x, drawn⟩ β) tr
      let aRam := fun i => r (Fin.castAdd admitted.logT i)
      let r₄ := fun i => r (Fin.natAdd (ReadConfig.native admitted).logKRam i)
      (roundChecks B.degreeBound B.rounds (B.combinedClaim ⟨x, drawn⟩ β) tr ++
          [⟨"terminal", decide (v' = terminalClaim (ReadConfig.native admitted) x.p x.r₃ drawn.τ
            drawn.γ ![β .registers, β .ram, β .output] aRam r₄ sent)⟩],
        ⟨x.p, aRam, r₄, drawn.γp, sent⟩, d) := by
  have run : (memoryRead admitted bitsOf x).eval d (readTranscript admitted bitsOf drawn β rounds
      sent) = ((readBatch (ReadConfig.native admitted) bitsOf).checks ⟨x, drawn⟩ β rounds sent,
        (readBatch (ReadConfig.native admitted) bitsOf).output ⟨x, drawn⟩ β rounds sent, d) := by
    rw [memoryRead_eq_bind, readTranscript]
    erw [Choreo.eval_bind]
    dsimp only
    erw [Choreo.eval_bind, Batch.eval_stage]
    exact Prod.ext ((List.nil_append _).trans (List.append_nil _)) (Prod.ext rfl rfl)
  have none : (readBatch (ReadConfig.native admitted) bitsOf).deferred = none := rfl
  rw [run]
  simp only [BatchSpec.checks, BatchSpec.output, BatchSpec.Terminal, BatchSpec.residual, none,
    ne_eq, not_true_eq_false, false_or, Option.map_none]
  erw [readBatch_expected]
  rfl

end Block

end BinaryJoltQed.Piop.Stages
