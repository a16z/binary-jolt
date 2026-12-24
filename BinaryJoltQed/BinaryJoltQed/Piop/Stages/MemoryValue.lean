import BinaryJoltQed.Piop.Memory.Value.Defs.Languages
import BinaryJoltQed.Piop.Stages.Batch

/-!
# The value evaluation `memory.value` as a draw and a batch

`memory.value` proves the three value claims that `memory.read` leaves at its round point
`(a_ram, r₄)` and the bit point `p`: `RegistersVal(a_reg, p, r₄)`, the protected
`RamVal(a_ram, p, r₄)` and `RamFinal(a_ram, p)`, with `a_reg` the last five coordinates of
`a_ram`. Each value is a sum over the cycles `j ∈ {0,1}ᵗ` of the writes before `r₄`
(`Memory.Value.inputLanguage`). The stage reduces them to four claims at a fresh cycle point
`r₅`: `RdWa(a_reg, r₅)`, `Store(r₅)`, `Inc(p, r₅)` and `RamRa(a_ram, r₅)`, and one claim per
port write table (none in RV64I). This file covers RV64I with a public program and no
continuation, where Rust's register coefficients are fixed to `(1, 0)`.

```
protocol
  input x
  run drawn ← fun _ => (ramCoefficients config).script x
  run e, oracles o ← fun _ => (valueBatch config).stage.script ⟨drawn.claims, drawn.value⟩
  output e, oracles o
```

* `input x`: the claims of `memory.read` that the stage consumes, `ValueInput`.
* The first `run` line is the one-draw stage `ramCoefficients`: the verifier draws the RAM
  coefficients `(γ_v, γ_f)`, which combine the two RAM claims into one member claim
  `γ_v (RamVal + ι) + γ_f (RamFinal + ι)`, with `ι = M̃₀(a_ram, p)` the initial memory. Its output
  `drawn` holds the input claims as `drawn.claims` and `(γ_v, γ_f)` as `drawn.value`.
* The second `run` line is the batch `valueBatch` of two members over the `t` cycle rounds of
  degree four, the registers and the RAM, on the input claims with the coefficients. Its
  output `e` holds the four claims at `r₅`.
* `output e, oracles o`: the stage's output claims are the batch's, `ValueOutput`.

The draw of `(γ_v, γ_f)` is charged to the draw stage, not to the batch: from three false
identities, the combined RAM claim is true with probability at most `1 / |F|` over the draw. The
batch then starts from the claims after the draw: its precondition `Pre` says that each member
claim is the sum of its polynomial over the cube, as `Batch.MemberFacts.pre_of_claim` demands.

## Main definitions

* `ValueMember`: the two members, `registers` and `ram`.
* `valueClaim`, `valuePolynomial`: each member's input claim and its polynomial in the cycle
  variables.
* `ValueSent`: the values the prover sends after the rounds, in wire order.
* `valueBatch`: the batch.
* `ramCoefficients`: the draw of `(γ_v, γ_f)` before the batch.
* `memoryValue`: the stage, one `protocol` block; `memoryValueTranscript`: its transcript.

## Main statements

* `memoryValue_eq_bind`: the block is the draw bound to the batch, by `rfl`.

`MemoryValueCert.lean` states what the verifier checks (`eval_memoryValue`) and certifies the
stage (`memoryValue_cert`).

## Implementation notes

Rust draws `γ_v` and `γ_f` as two scalar challenges; here they are one challenge of type
`Fin 2 → F`, `γ 0 = γ_v` and `γ 1 = γ_f` as in `Memory.Value.MemberData`, which is the same
distribution. Rust's register member draws its coefficients `(c_V, c_F)` only with a final
register state; without one they are `(1, 0)` and the register claim is `RegistersVal`. Each
member's polynomial is the polynomial of `Memory.Value` with no cycle fixed
(`Memory.Value.registerResidual`, `Memory.Value.ramResidual`), moved to Mathlib polynomials. The
prover sends the four values and the port write values as one message; Rust's `Skip(2)` between
them (the RAM member's copies of `Store` and `Inc`) puts nothing on the transcript.

## References

* `crates/binary-jolt-verifier/src/stages/memory/value/verify.rs::verify_stream` (lines 278-316):
  the draw (lines 305-307), then the batch.
* `crates/binary-jolt-verifier/src/stages/memory/value/mod.rs::draw_ordered_challenges`
  (lines 167-177): the RAM coefficients, then the register coefficients.
* `crates/binary-jolt-verifier/src/stages/memory/value/val_evaluation.rs::draw_challenges`
  (lines 112-127): the register coefficients `(1, 0)` without a final register state.
* `crates/binary-jolt-verifier/src/stages/memory/value/verify.rs`, `impl Batch for Prepared`
  (lines 416-581): the members' claims (`inputs`, lines 449-514), the sent values (`parts`,
  lines 426-442) and the terms (`native_terminal`, lines 537-580).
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
`crates/binary-jolt-verifier/src/stages/memory/value/verify.rs::native_terminal` (lines 545-575) -/
inductive ValueMember
  /-- `registers_val_evaluation`: the register writes before `r₄`. -/
  | registers
  /-- `ram_val_evaluation`: the RAM writes, before `r₄` and in all, combined by `(γ_v, γ_f)`. -/
  | ram
  deriving DecidableEq

/-- The two members form a finite type, as `BatchSpec.Member` asks. -/
instance : Fintype ValueMember :=
  ⟨{.registers, .ram}, fun m => by cases m <;> simp⟩

variable (config : ValueConfig)

/-- The member polynomials before the first round: no cycle variable is fixed yet. -/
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
claim states. With `ℓ(j) = lt(j, r₄)`, the registers' is `ℓ(j) RdWa(a_reg, j) (1 + Store(j))
Inc(p, j)` (`registerResidual`). The RAM's is `(γ_v ℓ(j) + γ_f) (RamRa(a_ram, j) Store(j) Inc(p, j)
+ ∑_P WA_P(a_ram, p, j)) + γ_v w eq(r₄, j) Store(j) Inc(p, j)` with the protection weight
`w = γ_p C̃(a_ram)` (`ramResidual`). -/
def valuePolynomial (x : MemberData config) (d : config.Oracle.Data) :
    ValueMember → MvPolynomial (Fin config.logT) F128
  | .registers => CPoly.polyRingEquiv (registerResidual config d x (noCyclesFixed config))
  | .ram => CPoly.polyRingEquiv (ramResidual config d x (noCyclesFixed config))

/-- **The values the prover sends after the rounds**, in wire order.
`crates/binary-jolt-verifier/src/stages/memory/value/verify.rs::ValueClaims::cells`
(lines 327-338) -/
structure ValueSent where
  /-- `rd_wa`, `store`, `inc` and `ram_ra` at `r₅`. -/
  values : Verifier.Stages.Memory.Value.Values
  /-- `wa_P = WA_P(a_ram, p, r₅)` for each port write table, in port order; none in RV64I. -/
  portValues : Fin config.portCount → F128

/-- **The batch of `memory.value`**: two members on all `t` cycle rounds, of degree four, from
the claims `valueClaim` about the polynomials `valuePolynomial`. The batch point is `r₅`. The
prover sends `rdWa`, `store`, `inc`, `ramRa` and `wa_P`, the true openings at `r₅`
(`nativeValuesAt`, `portValuesAt`). With `ℓ = lt(r₅, r₄)` and `w = γ_p C̃(a_ram)`, the terms are
`ℓ · rdWa · inc + ℓ · rdWa · store · inc` for the registers and
`γ_v ℓ · ramRa · store · inc + γ_f · ramRa · store · inc + γ_v w eq(r₄, r₅) · store · inc
+ (γ_v ℓ + γ_f) ∑_P wa_P` for the RAM. The output claims say that the sent values are the
openings at `(a_ram, p, r₅)` (`outputLanguage`).
`crates/binary-jolt-verifier/src/stages/memory/value/verify.rs`, `impl Batch for Prepared`
(lines 416-581); the degrees, `crates/binary-jolt-verifier/src/claims/val_evaluation.rs`
(lines 136-138 and 248-250) -/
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
        x.γ 0 * protectionWeightAt config x.input.γp x.input.aRam * eq x.input.r₄ r₅ *
          sent.values.store * sent.values.inc +
        (x.γ 0 * lt r₅ x.input.r₄ + x.γ 1) * ∑ P, sent.portValues P
  makeOutput x r₅ _ sent _ := ⟨x.input.aRam, x.input.p, r₅, sent.values, sent.portValues⟩
  summand := valuePolynomial config
  honestSent x r₅ d :=
    ⟨nativeValuesAt config x.input.aRam x.input.p r₅ d,
      portValuesAt config x.input.aRam x.input.p r₅ d⟩
  Pre x d := ∀ m, valueClaim config x m = Hosted.cubeSum (valuePolynomial config x d m)
  Post y d := (y, d) ∈ outputLanguage config

/-- **The draw of the RAM coefficients** `(γ_v, γ_f)` before the batch, from the three
identities of the claims of `memory.read` (`inputLanguage`) to the member claims of
`valueBatch`. It charges `1 / |F|`: if an identity fails, the combined claims hold only for `γ`
on a line, or never if the register identity fails.
`crates/binary-jolt-verifier/src/stages/memory/value/mod.rs::draw_ordered_challenges`
(lines 167-177) -/
def ramCoefficients :
    Stage config.Oracle (ValueInput config) (WithValue (ValueInput config) (Fin 2 → F128)) :=
  drawStage (Fin 2 → F128) (fun x d => (x, d) ∈ inputLanguage config)
    (fun drawn d => (valueBatch config).Pre ⟨drawn.claims, drawn.value⟩ d)
    (Fintype.card F128 : ℝ≥0∞)⁻¹

/-- **The messages and challenges of `memory.value`**: the draw of `(γ_v, γ_f)`, then the batch. -/
abbrev memoryValueSpec : OracleProtocolSpec :=
  (ramCoefficients config).spec.append fun _ => (valueBatch config).stage.specThenOutput

/-- **The transcript of `memory.value`**: the RAM coefficients `γ`, then the batch's transcript
`tr`. -/
def memoryValueTranscript (γ : Fin 2 → F128)
    (tr : OracleTranscript (valueBatch config).stage.spec) :
    OracleTranscript (memoryValueSpec config) :=
  Generic.Transcript.append _ (fun _ => _) ⟨γ, ⟨⟩⟩ (Generic.Transcript.append _ (fun _ => _) tr ⟨⟩)

/-- **`memory.value`**: the verifier draws `(γ_v, γ_f)`, and the batch reduces the register claim
and the combined RAM claim to the openings at `r₅`. -/
def memoryValue : Choreo.OracleScript (ValueInput config) config.Oracle (ValueOutput config)
    config.Oracle (memoryValueSpec config) Unit Unit :=
  protocol
    input x
    run drawn ← fun _ => (ramCoefficients config).script x
    run e, oracles o ← fun _ => (valueBatch config).stage.script ⟨drawn.claims, drawn.value⟩
    output e, oracles o

/-- **The block is the draw bound to the batch**, by definition. -/
theorem memoryValue_eq_bind :
    memoryValue config = fun x =>
      ((ramCoefficients config).script x).bind fun drawn =>
        ((valueBatch config).stage.script ⟨drawn.claims, drawn.value⟩).bind fun e =>
          outputLine e :=
  rfl

end BinaryJoltQed.Piop.Stages
