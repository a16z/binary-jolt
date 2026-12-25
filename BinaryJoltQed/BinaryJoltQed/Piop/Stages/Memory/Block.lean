import BinaryJoltQed.Piop.Memory.Value.Proofs.Relation
import BinaryJoltQed.Piop.Stages.Memory.ReadCert
import BinaryJoltQed.Piop.Stages.Memory.ValueCert
import BinaryJoltQed.Piop.Stages.Scope

/-!
# The block `memory.read` then `memory.value`

This block runs `memory.read` and then `memory.value` on three of its output claims, for RV64I
with a public program and no continuation. It is complete and round-by-round sound from the input
claims of `memory.read` to the output claims of `memory.value`, together with the claims of
`memory.read` that `memory.value` does not read.

The input claims are those of `memory.read` (`ReadValueInputHolds`): the four read claims, the
protected-write and output residuals at the bit point `p` and the cycle point `r₃`, and the mirror
claim at `r₃`. The output claims (`MemoryReadValueOutput.Holds`) are three groups:

* the openings of `memory.value` at `(a_ram, p, r₅)` (`Memory.Value.outputLanguage`);
* the four access claims of `memory.read`, `rs1Ra`, `rs2Ra`, `rdWa` at `(a_reg, r₄)` and `ramRa`
  at `(a_ram, r₄)` (`AccessClaimsHold`), which pass through `memory.value` untouched;
* the pending mirror claim at `r₃` and `a_ram` (`RamMirrorPending`), which also passes through.

`memory.value` consumes the three value claims `registersVal`, `ramVal`, `ramFinal` at the points
`a_ram`, `p`, `r₄` and the protection draw `γ_p` (`valueInputOfRead`). In transcript order, with
the formulas in the docstrings of `memoryReadStage` and `memoryValueStage`:

```
memory.read
  The verifier draws τ ∈ Fᵃ, γ = (γ₀, γ₁, γ₂) and γ_p.
  The verifier draws the batching coefficients (β_R, β_M, β_O).
  The prover and the verifier run a + t rounds of degree three; the challenges are (a_ram, r₄).
  The prover sends rs1Ra, rs2Ra, rdWa, registersVal, ramRa, ramVal and ramFinal.
  The verifier checks the terminal equation of step 5 of memoryReadStage.
memory.value, on registersVal, ramVal, ramFinal, a_ram, p, r₄ and γ_p
  The verifier draws the RAM coefficients (γ_v, γ_f).
  The verifier draws the batching coefficients (β_reg, β_ram).
  The prover and the verifier run t rounds of degree four; the challenges are r₅.
  The prover sends rdWa, store, inc and ramRa at r₅ (RV64I has no port write values).
  The verifier checks the terminal equation of step 5 of memoryValueStage.
```

The block in scope form is

```
protocol
  input x
  run y ← fun _ => (memoryReadStage admitted (valueOracleBits admitted)).script x
  run z, oracles o ← fun _ =>
    (memoryValueStage (ValueConfig.native admitted)).script (valueInputOfRead y.openings)
  output ⟨y, z⟩, oracles o
```

The error is the sum of the two stage errors, `(4a + 3t + 1) / |F| + (4t + 2) / |F|`, that is
`(4a + 7t + 3) / |F|` (`memoryReadValueStage_errBound`).

On the wire other stages can sit between the two: `memory.image` for a committed program, the
advice reduction with a genesis, and the continuation snapshots. This block covers the
configuration without them.

## Main definitions

* `valueOracleBits`: the bit table that `memory.read` reads from the data of `memory.value`.
* `valueInputOfRead`: the input of `memory.value` from the output of `memory.read`.
* `ReadValueInputHolds`, `MemoryReadValueOutput`, `MemoryReadValueOutput.Holds`: the claims
  before and after the block.
* `memoryReadValue`, `memoryReadValueTranscript`, `memoryReadValueStage`: the block, its
  transcript and the block as a stage.

## Main statements

* `memoryReadStage_post_iff`: the output claims of `memory.read` are the input claims of
  `memory.value` at `valueInputOfRead` and the claims that `memory.value` does not read.
* `eval_memoryReadValue`: the verifier's checks on a full transcript.
* `soundAt_memoryReadValue`, `completeAt_memoryReadValue`, `memoryReadValue_cert`: soundness,
  completeness and the certificate of the block.
* `memoryReadValueStage_errBound`: the error in closed form.

## References

* `crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` (lines 23-96): it runs
  `memory.read` (lines 41-53), then `memory.image` (lines 54-59), the advice reduction (lines
  61-68) and the continuation requests (lines 69-78) when they apply, then `memory.value` (lines
  79-96) on the output of `memory.read`.
* `crates/binary-jolt-verifier/src/stages/memory/value/verify.rs::from_upstream_with_evaluators`
  (lines 119-237): the input of `memory.value` from the output of `memory.read`. It rejects a
  final bit point other than the bit point of `router.slots` (lines 140-147), which the block
  absorbs by passing on the `p` of `memory.read`; it reads `registers_val`, `ram_val` (lines
  147-155, 222-234), `ram_final` (lines 212-221) and the protection weight `γ_p C̃(a_ram)`
  (line 174), which `memory.value` recomputes from `γ_p`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive Interaction OracleComp
open BinaryJoltQed.Protocol.EvalContext (mleAt)
open BinaryJoltQed.Verifier (Admitted)
open BinaryJoltQed.Verifier.Transcript (F128)
open BinaryJoltQed.Piop.Memory.Read (InputStatement InputHolds ReadConfig ReadOutput ReadValues
  trueValues threePartValue twoPartValue RamMirrorRestricted RamMirrorPending)
open BinaryJoltQed.Piop.Memory.Value (ValueConfig ValueInput inputLanguage outputLanguage)
open scoped ENNReal Interactive.Choreo.ProtocolNotation

variable (admitted : Admitted)

/-! ## Lemmas about the stages, to move to their files

The block uses them, so they come first. `readRegisterPoint_eq` and `readValues_eq_iff` belong
beside `Memory.Read.registerPoint` and `Memory.Read.trueValues`, `eval_runThenRun` in `Seq.lean`,
and `memoryValueStage_errBound` in `Memory/Value.lean`. -/

/-- The register point of `memory.read`, `Fin.natAdd` into the top five coordinates of `a_ram`,
is the slice of `memory.value`. -/
theorem readRegisterPoint_eq (aRam : Fin (ReadConfig.native admitted).logKRam → F128) :
    Memory.Read.registerPoint aRam = Memory.Value.registerPoint (ValueConfig.native admitted) aRam
    := by
  funext i
  have bound : (ReadConfig.native admitted).logKRam - 5 + i.val <
      (ReadConfig.native admitted).logKRam := by
    have : 5 ≤ (ReadConfig.native admitted).logKRam := (ReadConfig.native admitted).ramBound
    omega
  unfold Memory.Value.registerPoint Protocol.EvalContext.slice Protocol.EvalContext.coord
  split
  · rfl
  · exact absurd bound ‹_›

/-- Two value records are equal when their three value fields and their four access fields
are. -/
theorem readValues_eq_iff (v w : ReadValues) :
    v = w ↔ (v.registersVal = w.registersVal ∧ v.ramVal = w.ramVal ∧ v.ramFinal = w.ramFinal) ∧
      v.rs1Ra = w.rs1Ra ∧ v.rs2Ra = w.rs2Ra ∧ v.rdWa = w.rdWa ∧ v.ramRa = w.ramRa := by
  cases v
  cases w
  simp only [Verifier.Stages.Memory.Read.Values.mk.injEq]
  exact ⟨fun ⟨h₁, h₂, h₃, h₄, h₅, h₆, h₇⟩ => ⟨⟨h₄, h₆, h₇⟩, h₁, h₂, h₃, h₅⟩,
    fun ⟨⟨h₄, h₆, h₇⟩, h₁, h₂, h₃, h₅⟩ => ⟨h₁, h₂, h₃, h₄, h₅, h₆, h₇⟩⟩

/-- **The checks of two `run` lines and an `output` line**: on the transcripts `tr₁` of `s₁` and
`tr₂` of `s₂`, the checks of `s₁` and then those of `s₂` on `input y` of the output `y` of `s₁`;
the output is `out y z` of the two outputs, and the data is kept. -/
theorem eval_runThenRun {O : OracleBundle} {In Mid Mid' Out B : Type} {s₁ : Stage O In Mid}
    {s₂ : Stage O Mid' Out} (c₁ : s₁.Cert) (c₂ : s₂.Cert) (input : Mid → Mid')
    (out : Mid → Out → B) (x : In) (d : O.Data) (tr₁ : OracleTranscript s₁.spec)
    (tr₂ : OracleTranscript s₂.spec) :
    (((s₁.script x).bind fun y => (s₂.script (input y)).bind fun z => outputLine (out y z)).eval d
        (Generic.Transcript.append _ (fun _ => _) tr₁
          (Generic.Transcript.append _ (fun _ => _) tr₂ ⟨⟩))) =
      let first := (s₁.script x).eval d tr₁
      let second := (s₂.script (input first.2.1)).eval d tr₂
      (first.1 ++ second.1, out first.2.1 second.2.1, d) := by
  erw [Choreo.eval_bind]
  dsimp only
  rw [c₁.keeps x d tr₁]
  erw [Choreo.eval_bind]
  dsimp only
  rw [c₂.keeps _ d tr₂]
  exact Prod.ext (congrArg (_ ++ ·) (List.append_nil _)) rfl

/-- **The error of `memory.value`** is `(4t + 2) / |F|`: `1 / |F|` at `(γ_v, γ_f)`, `1 / |F|` at
`β` and `4 / |F|` at each of the `t` rounds of degree four. -/
theorem memoryValueStage_errBound (config : ValueConfig) :
    (memoryValueStage config).errBound = (4 * config.logT + 2 : ℝ≥0∞) / Fintype.card F128 := by
  have q : (Fintype.card F128 : NNReal) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
  have degree (j) : (valueBatch config).degree j = 4 := rfl
  have rounds : (valueBatch config).rounds = config.logT := rfl
  simp only [memoryValueStage, Stage.seq, ramCoefficients, drawStage, Batch.stage,
    BatchSpec.errBound, degree, Finset.sum_const, Finset.card_univ, Fintype.card_fin, rounds,
    nsmul_eq_mul, Nat.cast_ofNat, ENNReal.coe_div q]
  push_cast [div_eq_mul_inv]
  ring

/-! ## The records and the claims -/

/-- **The bit table of the data of `memory.value`.** For RV64I the data of `memory.value` is the
bit-table oracle `bitsOracle admitted` (`ValueConfig.native`), so `memory.read` reads the bit table
as it is. -/
abbrev valueOracleBits : (ValueConfig.native admitted).Oracle.Data → BitTable admitted :=
  fun d => d

variable {admitted}

/-- **The input of `memory.value`** from the output `y` of `memory.read`: the three value claims
`registersVal`, `ramVal`, `ramFinal`, the points `a_ram`, `p`, `r₄` and the draw `γ_p`.
`crates/binary-jolt-verifier/src/stages/memory/value/verify.rs::from_upstream_with_evaluators` -/
def valueInputOfRead (y : ReadOutput (ReadConfig.native admitted)) :
    ValueInput (ValueConfig.native admitted) :=
  ⟨y.values.registersVal, y.values.ramVal, y.values.ramFinal, y.aRam, y.p, y.r₄, y.γp⟩

/-- **The claims before the block**, those of `memory.read`: the six input claims `InputHolds` at
`(p, r₃)` and the mirror claim at `r₃` for the RAM chunks that Rust tests. -/
def ReadValueInputHolds (x : InputStatement admitted) (d : BitTable admitted) : Prop :=
  InputHolds admitted x d ∧
    RamMirrorRestricted (ReadConfig.native admitted) (readRamChunks _) x.r₃ d

/-- **The four access claims of `memory.read`**: `rs1Ra`, `rs2Ra`, `rdWa` are the openings at
`(a_reg, r₄)` and `ramRa` the opening at `(a_ram, r₄)` (`trueValues`). -/
def AccessClaimsHold (y : ReadOutput (ReadConfig.native admitted)) (d : BitTable admitted) :
    Prop :=
  let v := trueValues (ReadConfig.native admitted) d y.p y.γp y.aRam y.r₄
  y.values.rs1Ra = v.rs1Ra ∧ y.values.rs2Ra = v.rs2Ra ∧ y.values.rdWa = v.rdWa ∧
    y.values.ramRa = v.ramRa

/-- **The claims of `memory.read` that `memory.value` does not read**: the four access claims and
the pending mirror claim at `r₃` and `a_ram`. -/
def UntouchedReadClaims (y : ReadStageOutput (ReadConfig.native admitted))
    (d : BitTable admitted) : Prop :=
  AccessClaimsHold y.openings d ∧
    RamMirrorPending (ReadConfig.native admitted) (readRamChunks _) y.r₃ y.openings.aRam d

variable (admitted) in
/-- **The output of the block**: the output of `memory.read`, whose three value claims
`memory.value` has reduced, and the output of `memory.value`. -/
structure MemoryReadValueOutput where
  /-- The point `(a_ram, r₄)`, `p`, `γ_p`, the seven values and `r₃` of `memory.read`. -/
  read : ReadStageOutput (ReadConfig.native admitted)
  /-- The points `(a_ram, p, r₅)` and the openings of `memory.value`. -/
  value : Memory.Value.ValueOutput (ValueConfig.native admitted)

/-- **The claims after the block**: the openings of `memory.value` at `(a_ram, p, r₅)`, and the
claims of `memory.read` that `memory.value` does not read. -/
def MemoryReadValueOutput.Holds (z : MemoryReadValueOutput admitted) (d : BitTable admitted) :
    Prop :=
  (z.value, d) ∈ outputLanguage (ValueConfig.native admitted) ∧ UntouchedReadClaims z.read d

/-! ## The bridge between the two stages -/

/-- **The input claims of `memory.value` are the three value claims of `memory.read`**: at the
input built from `y`, the three identities of `inputLanguage` hold exactly when `registersVal`,
`ramVal` and `ramFinal` are the openings at their points (`inputLanguage_iff_valueClaims`). -/
theorem mem_inputLanguage_valueInputOfRead (y : ReadOutput (ReadConfig.native admitted))
    (d : BitTable admitted) :
    (valueInputOfRead y, d) ∈ inputLanguage (ValueConfig.native admitted) ↔
      let v := trueValues (ReadConfig.native admitted) d y.p y.γp y.aRam y.r₄
      y.values.registersVal = v.registersVal ∧ y.values.ramVal = v.ramVal ∧
        y.values.ramFinal = v.ramFinal := by
  refine (Memory.Value.inputLanguage_iff_valueClaims admitted _ d).trans ?_
  simp only [ValueInput.aReg, valueInputOfRead, trueValues, ← readRegisterPoint_eq,
    threePartValue, twoPartValue, mleAt, Finset.mul_sum, mul_assoc]
  exact Iff.rfl

/-- **The output claims of `memory.read` are the input claims of `memory.value` and the claims
it does not read.** Forward, for completeness: true openings give the three identities at
`valueInputOfRead`. Backward, for soundness: the three identities and the untouched claims give
all seven openings and the mirror claim. -/
theorem memoryReadStage_post_iff (y : ReadStageOutput (ReadConfig.native admitted))
    (d : BitTable admitted) :
    (memoryReadStage admitted (valueOracleBits admitted)).Post y d ↔
      (memoryValueStage (ValueConfig.native admitted)).Pre (valueInputOfRead y.openings) d ∧
        UntouchedReadClaims y d :=
  (and_congr_left' ((readValues_eq_iff _ _).trans (and_congr_left'
    (mem_inputLanguage_valueInputOfRead y.openings d).symm))).trans and_assoc

/-! ## The block -/

variable (admitted)

/-- **The messages and challenges of the block**: those of `memory.read`, then those of
`memory.value`. -/
abbrev memoryReadValueSpec : OracleProtocolSpec :=
  (memoryReadStage admitted (valueOracleBits admitted)).spec.append fun _ =>
    (memoryValueStage (ValueConfig.native admitted)).specThenOutput

/-- **The block**: `memory.read`, then `memory.value` on the input built from its output; the
output is both outputs. -/
def memoryReadValue : Choreo.OracleScript (InputStatement admitted)
    (ValueConfig.native admitted).Oracle (MemoryReadValueOutput admitted)
    (ValueConfig.native admitted).Oracle (memoryReadValueSpec admitted) Unit Unit :=
  protocol
    input x
    run y ← fun _ => (memoryReadStage admitted (valueOracleBits admitted)).script x
    run z, oracles o ← fun _ =>
      (memoryValueStage (ValueConfig.native admitted)).script (valueInputOfRead y.openings)
    output ⟨y, z⟩, oracles o

/-- **The transcript of the block**: the transcript `trRead` of `memory.read` (`readTranscript`),
then the transcript `trValue` of `memory.value` (`memoryValueTranscript`). -/
def memoryReadValueTranscript
    (trRead : OracleTranscript (memoryReadStage admitted (valueOracleBits admitted)).spec)
    (trValue : OracleTranscript (memoryValueStage (ValueConfig.native admitted)).spec) :
    OracleTranscript (memoryReadValueSpec admitted) :=
  Generic.Transcript.append _ (fun _ => _) trRead
    (Generic.Transcript.append _ (fun _ => _) trValue ⟨⟩)

/-- **The verifier's checks**, in transcript order: those of `memory.read` on `trRead`
(`eval_memoryRead`), then those of `memory.value` on `trValue` (`eval_memoryValue`), at the input
built from the output of `memory.read`. The output is the two outputs, and the data is kept. -/
theorem eval_memoryReadValue (x : InputStatement admitted) (d : BitTable admitted)
    (trRead : OracleTranscript (memoryReadStage admitted (valueOracleBits admitted)).spec)
    (trValue : OracleTranscript (memoryValueStage (ValueConfig.native admitted)).spec) :
    (memoryReadValue admitted x).eval d (memoryReadValueTranscript admitted trRead trValue) =
      let read := (memoryRead admitted (valueOracleBits admitted) x).eval d trRead
      let value := (memoryValue (ValueConfig.native admitted)
        (valueInputOfRead read.2.1.openings)).eval d trValue
      (read.1 ++ value.1, ⟨read.2.1, value.2.1⟩, d) :=
  eval_runThenRun (memoryRead_cert admitted _) (memoryValue_cert _)
    (fun y => valueInputOfRead y.openings) MemoryReadValueOutput.mk x d trRead trValue

/-- **The block as a stage**, from the claims before the block to the claims after it. Each
challenge is charged by the stage that draws it. -/
def memoryReadValueStage :
    Stage (ValueConfig.native admitted).Oracle (InputStatement admitted)
      (MemoryReadValueOutput admitted) where
  spec := memoryReadValueSpec admitted
  script := memoryReadValue admitted
  Pre := ReadValueInputHolds
  Post := MemoryReadValueOutput.Holds
  err := (memoryReadStage admitted (valueOracleBits admitted)).errThen
    (memoryValueStage (ValueConfig.native admitted)).errThenOutput
  errBound := (memoryReadStage admitted (valueOracleBits admitted)).errBound +
    (memoryValueStage (ValueConfig.native admitted)).errBound

/-! ## Soundness and completeness -/

/-- **The block is sound**: from false claims before the block, a run ends with true claims after
it only through a bad challenge of `memory.read` or of `memory.value`. If a value claim of
`memory.read` is false, the input claims of `memory.value` are false and `memory.value` catches
it; the untouched claims ride past `memory.value`, which keeps the data. -/
theorem soundAt_memoryReadValue (x : InputStatement admitted) (d : BitTable admitted) :
    SoundAt (memoryReadValue admitted x) d (ReadValueInputHolds x d) MemoryReadValueOutput.Holds
      (memoryReadValueStage admitted).err := by
  refine (memoryRead_cert admitted _).bindScope (frame := True) (fun h => h.1) fun y => ?_
  refine (memoryValue_cert _).bindScope
    (fun h => ⟨(memoryReadStage_post_iff y d).mpr h, trivial⟩) fun z => ?_
  exact soundAt_output id

/-- **The block is complete**: from true claims before the block, every honest run accepts, keeps
the data and ends with true claims after it. -/
theorem completeAt_memoryReadValue {x : InputStatement admitted} {d : BitTable admitted}
    (pre : ReadValueInputHolds x d) :
    CompleteAt (memoryReadValue admitted x) d fun z e => e = d ∧ z.Holds d := by
  refine (memoryRead_cert admitted _).bindComplete pre fun y post => ?_
  have bridge := (memoryReadStage_post_iff y d).mp post
  refine (memoryValue_cert _).bindComplete bridge.1 fun z post => ?_
  exact completeAt_output ⟨rfl, post, bridge.2⟩

/-- **The block is certified**, with the sum of the errors of the two stages. -/
theorem memoryReadValue_cert : (memoryReadValueStage admitted).Cert :=
  Stage.Cert.of_inputs (fun x d => eval_bind_keeps ((memoryRead_cert admitted _).keeps x d)
      fun _ => eval_bind_keeps ((memoryValue_cert _).keeps _ d) fun _ _ => rfl)
    (fun _ _ pre => completeAt_memoryReadValue admitted pre) (soundAt_memoryReadValue admitted)
    ((memoryRead_cert admitted _).sum_errThen_le (memoryValue_cert _).sum_errThenOutput_le)

/-- **The error of the block** is `(4a + 7t + 3) / |F|`: `(4a + 3t + 1) / |F|` for `memory.read`
(`memoryReadStage_errBound`) and `(4t + 2) / |F|` for `memory.value`
(`memoryValueStage_errBound`). -/
theorem memoryReadValueStage_errBound : (memoryReadValueStage admitted).errBound =
    (4 * (ReadConfig.native admitted).logKRam + 7 * admitted.logT + 3 : ℝ≥0∞) /
      Fintype.card F128 := by
  rw [show (memoryReadValueStage admitted).errBound = _ + _ from rfl, memoryReadStage_errBound,
    memoryValueStage_errBound, ENNReal.div_add_div_same]
  congr 1
  ring

end BinaryJoltQed.Piop.Stages
