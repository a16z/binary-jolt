import BinaryJoltQed.Piop.Memory.Value.Defs.Languages
import BinaryJoltQed.Piop.Stages.Seq

/-!
# The value evaluation `memory.value` as a draw and a batch

`memory.value` proves the three value claims that `memory.read` leaves at the cycle point `r₄`,
the bit point `p` and the RAM address `a_ram`, whose last five coordinates are the register
address `a_reg`: `RegistersVal(a_reg, p, r₄)`, the protected `RamVal(a_ram, p, r₄)` and
`RamFinal(a_ram, p)`. With `ℓ(j) = lt(j, r₄)`, the initial memory `ι = M̃₀(a_ram, p)` and the
protection weight `w = γ_p C̃(a_ram)`, where `C` is the indicator of the protected words
(`Tables.protectedMask`) and `γ_p` is the protection draw of `memory.read`, the claims are true
when three identities hold, sums over the cycles `j ∈ {0,1}ᵗ` (`Memory.Value.inputLanguage`):

* `RegistersVal = ∑_j ℓ(j) RdWa(a_reg, j) (1 + Store(j)) Inc(p, j)`;
* `RamVal + ι = ∑_j (ℓ(j) (RamRa(a_ram, j) Store(j) Inc(p, j) + ∑_P WA_P(a_ram, p, j))
  + w eq(r₄, j) Store(j) Inc(p, j))`;
* `RamFinal + ι = ∑_j (RamRa(a_ram, j) Store(j) Inc(p, j) + ∑_P WA_P(a_ram, p, j))`.

The stage reduces them to claims at a fresh cycle point `r₅`: the sent values are
`RdWa(a_reg, r₅)`, `Store(r₅)`, `Inc(p, r₅)`, `RamRa(a_ram, r₅)` and `WA_P(a_ram, p, r₅)` for
each port write table `P` (`Memory.Value.outputLanguage`). This file covers RV64I with a public
program: no continuation (so no register snapshots, and Rust's register coefficients are
`(1, 0)`), no private advice genesis in the RAM claims, and no pair writes (`rd_reflected`,
`inc_hi`). Port write tables are kept; RV64I has none.

The block `memoryValue` is two stages in sequence:

```
protocol
  input x
  run drawn ← fun _ => (ramCoefficients config).script x
  run e, oracles o ← fun _ => (valueBatch config).stage.script ⟨drawn.claims, drawn.value⟩
  output e, oracles o
```

* The first `run` is the draw `ramCoefficients`: the verifier draws the RAM coefficients
  `(γ_v, γ_f)`, and `drawn` holds them beside the claims `x` of `memory.read`.
* The second `run` is the batch `valueBatch` of two members, the registers and the RAM, over the
  `t` cycle rounds, on the claims and the coefficients (`γ 0 = γ_v`, `γ 1 = γ_f`).
* The output `e` is the claims that the sent values are the openings at `r₅` (the points above),
  and `oracles o` passes the committed data on unchanged.

`memoryValueStage` lists the verifier's steps and the error. If an identity fails, the member
claims of the batch hold with probability at most `1 / |F|` over `(γ_v, γ_f)`.

## Main definitions

* `ValueMember`: the two members, `registers` and `ram`.
* `noCyclesFixed`: the empty list of fixed cycle challenges.
* `valueClaim`, `valuePolynomial`: each member's input claim and its polynomial in the cycle
  variables.
* `ValueSent`: the values the prover sends after the rounds.
* `valueBatch`: the batch; `ramCoefficients`: the draw of `(γ_v, γ_f)` before it.
* `memoryValueStage`: the stage, with its claims and its error.
* `memoryValue`: the stage's block; `memoryValueTranscript`: its transcript.

## Main statements

* `memoryValueStage_errBound`: the error of the stage is `(4t + 2) / |F|`.
* `memoryValue_eq_script`: the block is the script of the stage, by `rfl`.
* `eval_memoryValue`: the verifier's checks on a full transcript, in transcript order.

`Memory/ValueCert.lean` certifies the stage (`memoryValueStage_cert`).

## Implementation notes

Rust draws `γ_v` and `γ_f` as two scalar challenges; here they are one challenge of type
`Fin 2 → F`, `γ 0 = γ_v` and `γ 1 = γ_f` as in `Memory.Value.MemberData`, which is the same
distribution. Rust's register claim is `c_V RegistersVal + c_V RegistersInitial + c_F
(RegistersFinal + RegistersInitial)`: without a continuation `(c_V, c_F) = (1, 0)` and
`RegistersInitial = 0`, so it is `RegistersVal`. Each member's polynomial is the one of
`Memory.Value` with no cycle fixed (`registerResidual`, `ramResidual`), moved to Mathlib
polynomials. After the rounds Rust's events are `(Send, 4 + pair)`, `(Skip, 2)` and
`(Send, writers)`: it sends `rdWa, store, inc`, then the `pair` pair-write values (`pair = 0`
here), then `ramRa`, skips the RAM member's copies of `Store` and `Inc`, which put nothing on the
transcript, and sends the port write values. Here the four values and the port write values are one
message.

## Interface with memory.read

The stage reads `ValueInput config`, `⟨registersVal, ramVal, ramFinal, aRam, p, r₄, γp⟩`: the
three claims of `memory.read`, the parts `a_ram` and `r₄` of its point, the bit part `p` of its
final point and its protection draw `γ_p` (Rust passes `w = γ_p C̃(a_ram)` instead). Before the
draw, Rust checks that the three claims of `memory.read` share their address, bit and cycle
points and have the expected lengths
(`stages/memory/value/mod.rs::MemoryValueBatchSumchecks::from_points`,
lines 72-86 and 108-116), that the bit point is the bit point of `router.slots`
(`crates/binary-jolt-verifier/src/stages/memory/value/verify.rs::from_upstream_with_evaluators`,
lines 141-148), and that the snapshots, the image source and the final RAM source match the
continuation role and the program mode (same function, lines 165-170, 178-209 and 212-221).
`ValueInput` holds one copy of each point, so these checks
hold by construction here: they belong to the block that builds the record from the output of
`memory.read` (`valueInputOfRead` in `Memory/Block.lean`), and that stage's proof of its output
claims gives `(input, d) ∈ Memory.Value.inputLanguage config`.

## References

* `crates/binary-jolt-verifier/src/stages/memory/value/verify.rs::verify_stream` (lines 278-316):
  the draw (lines 305-307), then the batch. In the same file, the advice genesis is at lines
  495-500 and the pair writes at lines 391-395 and 427.
* `crates/binary-jolt-verifier/src/stages/memory/value/val_evaluation.rs::draw_challenges`
  (lines 112-127): the register coefficients `(1, 0)` without a final register state.
* `crates/binary-jolt-verifier/src/stages/memory/value/verify.rs::from_upstream_with_evaluators`:
  the record from `memory.read`.
* The boundary values and the pair writes:
`crates/binary-jolt-verifier/src/stages/memory/value/mod.rs::MemoryValueBatchSumchecks::from_points`
  (lines 133-139: `RegistersInitial` is zero without a continuation; line 155: pair writes come
  with the GF families).
* `crates/binary-jolt-verifier/src/claims/val_evaluation.rs::RegistersValEvaluationSymbolic`:
  the register claim, its `input_expression` (lines 152-159). The RAM term:
  `claims/val_evaluation.rs::RamValEvaluationSymbolic::output_expression` (lines 298-324).
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive Interaction OracleComp
open Memory.Value
open Protocol (lt eq)
open Verifier.Transcript (F128)
open scoped ENNReal Interactive.Choreo.ProtocolNotation

attribute [local instance] Memory.Value.fieldComparison Memory.Value.lawfulFieldComparison

/-- **The two members of `memory.value`**, in Rust's order.
`crates/binary-jolt-verifier/src/stages/memory/value/verify.rs::native_terminal` (lines 537-580) -/
inductive ValueMember
  /-- `registers_val_evaluation`: the register writes before `r₄`. -/
  | registers
  /-- `ram_val_evaluation`: the RAM writes, before `r₄` and in all, combined by `(γ_v, γ_f)`. -/
  | ram
  deriving DecidableEq

/-- The two members form a finite type, as `BatchSpec.Member` asks. -/
instance : Fintype ValueMember :=
  ⟨{.registers, .ram}, fun m => by cases m <;> simp⟩

/-- The batched sum of `memory.value` has two terms, the registers' and the RAM's. -/
theorem sum_valueMember (f : ValueMember → F128) : ∑ m, f m = f .registers + f .ram :=
  Finset.sum_pair (by decide)

/-- **The register address is the same in both stages.** The register address
`a_reg = (a_ram)_{a−5..a−1}` that `memory.read` reads from its RAM address is the one that
`memory.value` reads. -/
theorem readRegisterPoint_eq (admitted : Verifier.Admitted)
    (aRam : Fin (Memory.Read.ReadConfig.native admitted).logKRam → F128) :
    Memory.Read.registerPoint aRam = Memory.Value.registerPoint (ValueConfig.native admitted) aRam
    := by
  funext i
  have bound : (Memory.Read.ReadConfig.native admitted).logKRam - 5 + i.val <
      (Memory.Read.ReadConfig.native admitted).logKRam := by
    have : 5 ≤ (Memory.Read.ReadConfig.native admitted).logKRam :=
      (Memory.Read.ReadConfig.native admitted).ramBound
    omega
  unfold Memory.Value.registerPoint Protocol.EvalContext.slice Protocol.EvalContext.coord
  split
  · rfl
  · exact absurd bound ‹_›

variable (config : ValueConfig)

/-- No cycle variable fixed: the empty list of challenges, with which `registerResidual` and
`ramResidual` are the members' whole polynomials. -/
def noCyclesFixed : FixedCycles config config.logT :=
  ⟨[], Nat.zero_add _⟩

/-- **The input claim of each member**, from the claims of `memory.read` and `(γ_v, γ_f)`:
`RegistersVal` for the registers, and `γ_v (RamVal + ι) + γ_f (RamFinal + ι)` for the RAM, with
`ι = M̃₀(a_ram, p)` (`initialMemoryAt`). Rust adds `RamInitialInput + RamInitialImage` to both RAM
claims, which is `ι` for a public program.
`crates/binary-jolt-verifier/src/stages/memory/value/verify.rs::inputs` (lines 449-514) -/
def valueClaim (x : MemberData config) : ValueMember → F128
  | .registers => x.input.registersVal
  | .ram =>
    x.γ 0 * (x.input.ramVal + initialMemoryAt config x.input.aRam x.input.p) +
      x.γ 1 * (x.input.ramFinal + initialMemoryAt config x.input.aRam x.input.p)

/-- **The polynomial of each member** in the `t` cycle variables, whose sum over `{0,1}ᵗ` its
claim states. Each factor below is the multilinear extension of its cycle table, so each
polynomial has degree at most four in each variable. With `ℓ(j) = lt(j, r₄)`, the registers' is
`ℓ(j) RdWa(a_reg, j) (1 + Store(j)) Inc(p, j)` (`registerResidual`, which writes the two products
out). The RAM's is `(γ_v ℓ(j) + γ_f) (RamRa(a_ram, j) Store(j) Inc(p, j) + ∑_P WA_P(a_ram, p, j))
+ γ_v w eq(r₄, j) Store(j) Inc(p, j)` with the protection weight `w = γ_p C̃(a_ram)`
(`ramResidual`, which groups it as the RAM product, the protection term and the port sum). -/
def valuePolynomial (x : MemberData config) (d : config.Oracle.Data) :
    ValueMember → MvPolynomial (Fin config.logT) F128
  | .registers => CPoly.polyRingEquiv (registerResidual config d x (noCyclesFixed config))
  | .ram => CPoly.polyRingEquiv (ramResidual config d x (noCyclesFixed config))

/-- **The values the prover sends after the rounds**, in wire order.
`crates/binary-jolt-verifier/src/stages/memory/value/verify.rs::ValueClaims::cells`
(lines 327-338) -/
@[ext]
structure ValueSent where
  /-- `rdWa = RdWa(a_reg, r₅)`, `store = Store(r₅)`, `inc = Inc(p, r₅)` and
  `ramRa = RamRa(a_ram, r₅)`. -/
  values : Verifier.Stages.Memory.Value.Values
  /-- `wa_P = WA_P(a_ram, p, r₅)` for each port write table, in port order; none in RV64I. -/
  portValues : Fin config.portCount → F128

/-- **The batch of `memory.value`**: two members on all `t` cycle rounds, of degree four, from
the claims `valueClaim` about the polynomials `valuePolynomial`, at the batch point `r₅`. The
honest prover sends the openings at `r₅` (`nativeValuesAt`, `portValuesAt`), the terms are those
of step 5 of `memoryValueStage` in Rust's order, and the output claims are `outputLanguage`.
`crates/binary-jolt-verifier/src/stages/memory/value/verify.rs::Prepared` (lines 416-581,
`impl Batch for Prepared`);
the degrees,
`crates/binary-jolt-verifier/src/claims/val_evaluation.rs::RegistersValEvaluationSymbolic::degree`
(lines 136-138) and `claims/val_evaluation.rs::RamValEvaluationSymbolic::degree` (lines 248-250) -/
def valueBatch : Batch config.Oracle (MemberData config) (ValueOutput config) where
  Member := ValueMember
  rounds := config.logT
  window _ := MemberWindow.full
  degree _ := 4
  degree_pos _ := by decide
  deferred := none
  Points := Fin config.logT → F128
  SentOut := ValueSent config
  points _ r₅ := r₅
  claim := valueClaim config
  term x r₅ sent
    | .registers =>
      lt r₅ x.input.r₄ * sent.values.rdWa * sent.values.inc +
        lt r₅ x.input.r₄ * sent.values.rdWa * sent.values.store * sent.values.inc
    | .ram =>
      x.γ 0 * lt r₅ x.input.r₄ * sent.values.ramRa * sent.values.store * sent.values.inc +
        x.γ 1 * sent.values.ramRa * sent.values.store * sent.values.inc +
        (x.γ 0 * lt r₅ x.input.r₄ + x.γ 1) * ∑ P, sent.portValues P +
        x.γ 0 * protectionWeightAt config x.input.γp x.input.aRam * eq x.input.r₄ r₅ *
          sent.values.store * sent.values.inc
  makeOutput x r₅ _ sent _ := ⟨x.input.aRam, x.input.p, r₅, sent.values, sent.portValues⟩
  summand := valuePolynomial config
  honestSent x r₅ d :=
    ⟨nativeValuesAt config x.input.aRam x.input.p r₅ d,
      portValuesAt config x.input.aRam x.input.p r₅ d⟩
  Pre x d := ∀ m, valueClaim config x m = Hosted.cubeSum (valuePolynomial config x d m)
  Post y d := (y, d) ∈ outputLanguage config

/-- **The draw of the RAM coefficients** `(γ_v, γ_f)` before the batch, from the three
identities of the claims of `memory.read` (`inputLanguage`) to the member claims of
`valueBatch`. It charges `1 / |F|`: if a RAM identity fails, the combined RAM claim holds only
for `(γ_v, γ_f)` on a line, and if the register identity fails, the register claim never holds.
`crates/binary-jolt-verifier/src/stages/memory/value/mod.rs::draw_ordered_challenges`
(lines 167-177) -/
def ramCoefficients :
    Stage config.Oracle (ValueInput config) (WithValue (ValueInput config) (Fin 2 → F128)) :=
  drawStage (Fin 2 → F128) (fun x d => (x, d) ∈ inputLanguage config)
    (fun drawn d => (valueBatch config).Pre ⟨drawn.claims, drawn.value⟩ d)
    (Fintype.card F128 : ℝ≥0∞)⁻¹

/-- **`memory.value`**, from the three identities of the claims of `memory.read`
(`inputLanguage`) to the claims that the sent values are the openings at `r₅`
(`outputLanguage`). With `ι = M̃₀(a_ram, p)`, `ℓ = lt(r₅, r₄)` and `w = γ_p C̃(a_ram)`, and after
the point checks that the record `ValueInput` makes hold by construction (see "Interface with
memory.read" in the module docstring):

1. The verifier draws the RAM coefficients `(γ_v, γ_f)` (`ramCoefficients`).
2. It draws the batching coefficients `(β_reg, β_ram)`, written `β .registers` and `β .ram` in
   `eval_memoryValue`.
3. The `t` rounds of degree four run from the combined claim
   `target₀ = β_reg RegistersVal + β_ram (γ_v (RamVal + ι) + γ_f (RamFinal + ι))`. In round `i`
   the prover sends `gᵢ`, of degree at most four, without its coefficient of `X`; the verifier
   recovers that coefficient from `gᵢ(0) + gᵢ(1) = targetᵢ`, draws `rᵢ` and sets
   `targetᵢ₊₁ = gᵢ(rᵢ)`. The round check therefore holds by construction, and the rounds constrain
   the prover only through the final value. The challenges are the point `r₅` and the last target
   is the final value `v'`.
4. The prover sends `rdWa, store, inc, ramRa` and `wa_P` for each port write table.
5. The verifier checks `v' = β_reg (ℓ · rdWa · inc + ℓ · rdWa · store · inc) + β_ram (γ_v ℓ ·
   ramRa · store · inc + γ_f · ramRa · store · inc + (γ_v ℓ + γ_f) ∑_P wa_P + γ_v w eq(r₄, r₅) ·
   store · inc)`.
6. It outputs the claims that the sent values are the openings at `r₅`.

The error is `1 / |F|` at `(γ_v, γ_f)`, `1 / |F|` at `(β_reg, β_ram)` and `4 / |F|` at each of
the `t` rounds (`memoryValueStage_errBound`). As in `Batch`, the sent values are a message before
the terminal check; Rust appends them to the transcript after it, and no challenge falls between
the two. -/
def memoryValueStage : Stage config.Oracle (ValueInput config) (ValueOutput config) :=
  (ramCoefficients config).seq (valueBatch config).stage fun drawn => ⟨drawn.claims, drawn.value⟩

/-- **The error of `memory.value`** is `(4t + 2) / |F|`: `1 / |F|` at `(γ_v, γ_f)`
(`ramCoefficients`), `1 / |F|` at `β` and `4 / |F|` at each of the `t` rounds of degree four. -/
theorem memoryValueStage_errBound :
    (memoryValueStage config).errBound = (4 * config.logT + 2 : ℝ≥0∞) / Fintype.card F128 := by
  have q : (Fintype.card F128 : NNReal) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
  have degree (j) : (valueBatch config).degree j = 4 := rfl
  have rounds : (valueBatch config).rounds = config.logT := rfl
  simp only [memoryValueStage, Stage.seq, ramCoefficients, drawStage, Batch.stage,
    BatchSpec.errBound, degree, Finset.sum_const, Finset.card_univ, Fintype.card_fin, rounds,
    nsmul_eq_mul, Nat.cast_ofNat, ENNReal.coe_div q]
  push_cast [div_eq_mul_inv]
  ring

/-- **The block of `memory.value`**: the draw of `(γ_v, γ_f)`, then the batch on the claims of
`memory.read` with `(γ_v, γ_f)`. -/
def memoryValue : Choreo.OracleScript (ValueInput config) config.Oracle (ValueOutput config)
    config.Oracle (memoryValueStage config).spec Unit Unit :=
  protocol
    input x
    run drawn ← fun _ => (ramCoefficients config).script x
    run e, oracles o ← fun _ => (valueBatch config).stage.script ⟨drawn.claims, drawn.value⟩
    output e, oracles o

/-- **The block is the script of the stage** `memoryValueStage`, the draw `ramCoefficients`
followed by the batch `valueBatch` (`Stage.seq`), by definition. -/
theorem memoryValue_eq_script : memoryValue config = (memoryValueStage config).script :=
  rfl

/-- **The transcript of `memory.value`**, in transcript order: the RAM coefficients `γ`, the
batching coefficients `β`, the rounds, the four values and the port write values `wa`. -/
def memoryValueTranscript (γ : Fin 2 → F128) (β : ValueMember → F128)
    (rounds : OracleTranscript (valueBatch config).roundsSpec)
    (values : Verifier.Stages.Memory.Value.Values) (wa : Fin config.portCount → F128) :
    OracleTranscript (memoryValueStage config).spec :=
  (ramCoefficients config).seqTranscript (valueBatch config).stage ⟨γ, ⟨⟩⟩
    ((valueBatch config).transcript β rounds ⟨values, wa⟩)

/-- **The verifier's checks**, in transcript order (steps 1-6 of `memoryValueStage`). On the
draws `γ = (γ_v, γ_f)` and `β`, the rounds and the sent values, the verifier makes the round
checks of the rounds `gᵢ`, `rᵢ`, with each coefficient of `X` recovered from its target
(`decode`), from the combined claim; they give `r₅` and `v'`. It then makes the terminal check
and outputs the sent values as the openings at `r₅`. Because each coefficient of `X` is
recovered from the target, the round checks pass on every transcript
(`roundChecks_decodeRounds`), so the terminal check is the test. -/
theorem eval_memoryValue (x : ValueInput config) (d : config.Oracle.Data) (γ : Fin 2 → F128)
    (β : ValueMember → F128) (rounds : OracleTranscript (valueBatch config).roundsSpec)
    (rdWa store inc ramRa : F128) (wa : Fin config.portCount → F128) :
    (memoryValue config x).eval d
        (memoryValueTranscript config γ β rounds ⟨rdWa, store, inc, ramRa⟩ wa) =
      let γ_v := γ 0
      let γ_f := γ 1
      let ι := initialMemoryAt config x.aRam x.p
      let claim := β .registers * x.registersVal +
        β .ram * (γ_v * (x.ramVal + ι) + γ_f * (x.ramFinal + ι))
      let tr := (valueBatch config).decode claim rounds
      let r₅ := (valueBatch config).point tr
      let v' := (valueBatch config).finalValue claim tr
      let ℓ := lt r₅ x.r₄
      let w := protectionWeightAt config x.γp x.aRam
      ((valueBatch config).roundChecks claim tr ++
          [⟨"terminal", decide (v' = β .registers * (ℓ * rdWa * inc + ℓ * rdWa * store * inc) +
            β .ram * (γ_v * ℓ * ramRa * store * inc + γ_f * ramRa * store * inc +
              (γ_v * ℓ + γ_f) * ∑ P, wa P + γ_v * w * eq x.r₄ r₅ * store * inc))⟩],
        ⟨x.aRam, x.p, r₅, ⟨rdWa, store, inc, ramRa⟩, wa⟩, d) := by
  have split (f : (valueBatch config).Member → F128) : ∑ m, f m = f .registers + f .ram :=
    sum_valueMember f
  rw [memoryValue_eq_script]
  dsimp -zeta only [memoryValueStage, ramCoefficients, memoryValueTranscript]
  refine (eval_drawStage_seq (valueBatch config) _ x d γ β rounds _).trans ?_
  simp only [BatchSpec.Terminal, BatchSpec.residual, BatchSpec.combinedClaim, split,
    (valueBatch config).expected_of_full (fun _ => rfl) rfl _ _ β ⟨⟨rdWa, store, inc, ramRa⟩, wa⟩,
    show (valueBatch config).deferred = none from rfl, ne_eq, not_true_eq_false, false_or,
    Option.map_none]
  rfl

end BinaryJoltQed.Piop.Stages
