import BinaryJoltQed.Piop.Memory.Value.Proofs.Relation
import BinaryJoltQed.Piop.Stages.Memory.ReadCert
import BinaryJoltQed.Piop.Stages.Memory.ValueCert
import BinaryJoltQed.Piop.Stages.Scope

/-!
# The block `memory.read` then `memory.value`

The block runs `memory.read` and then `memory.value` on three of its output claims, for RV64I with
a public program and no continuation. Its input claims are those of `memory.read`
(`ReadValueInputHolds`): the four read claims and the protected-write residual at the bit point
`p` and the cycle point `r₃`, the output residual at `p`, and the mirror claim at `r₃`. Its output
claims (`MemoryReadValueOutput.Holds`) are the openings of `memory.value` at `(a_ram, p, r₅)` and
the claims of `memory.read` that pass through `memory.value` untouched (`UntouchedReadClaims`):
the four access claims `rs1Ra`, `rs2Ra`, `rdWa` at `(a_reg, r₄)` and `ramRa` at `(a_ram, r₄)`, and
the pending mirror claim at `r₃` and `a_ram`. `memory.value` consumes the three value claims
`registersVal`, `ramVal`, `ramFinal`, the points `a_ram`, `p`, `r₄` and the draw `γ_p`
(`valueInputOfRead`). In transcript order, with the formulas in the docstrings of
`memoryReadStage` and `memoryValueStage`:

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

The block `memoryReadValue` is this script:

```
protocol
  input x
  run y ← fun _ => (memoryReadStage admitted (valueOracleBits admitted)).script x
  run z, oracles o ← fun _ =>
    (memoryValueStage (ValueConfig.native admitted)).script (valueInputOfRead y.openings)
  output ⟨y, z⟩, oracles o
```

* The first `run` is `memory.read` on the input claims `x`; `y` is its output.
* The second `run` is `memory.value` on the three value claims, the points and `γ_p` of `y`
  (`valueInputOfRead y.openings`); `z` is its output, and `oracles o` is the committed data,
  which the block passes on unchanged.
* The output line keeps both outputs (`MemoryReadValueOutput`), so that the claims of
  `memory.read` that `memory.value` does not read stay available to later stages.

Its error is the sum `(4a + 3t + 1) / |F| + (4t + 2) / |F| = (4a + 7t + 3) / |F|` of the errors
of the two stages. On the wire other stages can sit between the two: `memory.image` for a
committed program, the advice reduction with a genesis and the continuation snapshots. This block
covers the configuration without them.

## Main definitions

* `valueOracleBits`, `valueInputOfRead`: the bit table of the data of `memory.value`, and the input
  of `memory.value` from the output of `memory.read`.
* `ReadValueInputHolds`, `UntouchedReadClaims`, `MemoryReadValueOutput`: the claims before the
  block, the claims that pass `memory.value`, and the output with its claims.
* `memoryReadValue`, `memoryReadValueTranscript`, `memoryReadValueStage`: the block, its
  transcript and the block as a stage.

## Main statements

* `memoryReadValue_eq_bind`: the block is the two `run` lines and the output line, by `rfl`.
* `memoryReadStage_post_iff`: the output claims of `memory.read` are the input claims of
  `memory.value` at `valueInputOfRead` and the untouched claims.
* `eval_memoryReadValue`, `soundAt_memoryReadValue`, `completeAt_memoryReadValue`,
  `memoryReadValue_cert`, `memoryReadValueStage_errBound`: the checks, soundness, completeness,
  certificate and error of the block.

## Implementation notes

The block is its own `Stage` and not `Stage.seq`, because `Stage.seq` outputs only the second
stage's output, while this block must keep the claims of `memory.read` that `memory.value` does
not read. `valueOracleBits` exists because `memoryReadStage` takes the map from the committed
data to the bit table as an argument, and for RV64I the data of `memory.value` is the bit table
itself, so the map is the identity.

## References

* `crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` (lines 23-262) runs
  `memory.read` (lines 41-53), then `memory.image` (54-59), the advice reduction (62-68) and the
  continuation requests (69-78) when they apply, then `memory.value` (79-97).
* `crates/binary-jolt-verifier/src/stages/memory/value/verify.rs::from_upstream_with_evaluators`
  (lines 119-237) builds the input of `memory.value` from the output of `memory.read`. It rejects
  a bit point other than that of `router.slots` (lines 141-148), which holds by construction:
  `memory.value` uses the `p` of `memory.read`, which the composition takes from `router.slots`
  (see `Memory/Read.lean`). It reads the points and `registers_val`, `ram_val` (lines 149-158,
  222-236), `ram_final` (212-221) and the weight `γ_p C̃(a_ram)` (174), which `memory.value`
  computes from `γ_p`.
* `stream.rs::verify` (lines 90-94) also passes `memory.value` the cached evaluation of the input
  words, and `value/verify.rs::from_upstream_with_evaluators` (lines 178-211) computes
  `ram_initial_image` from the public program. Both are public functions of the program, which
  `memory.value` computes as `ι = M̃₀(a_ram, p)`, so they are not in the input record
  `valueInputOfRead`.
-/
noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive Interaction OracleComp
open BinaryJoltQed.Protocol.EvalContext (mleAt)
open BinaryJoltQed.Verifier (Admitted)
open BinaryJoltQed.Verifier.Transcript (F128)
open BinaryJoltQed.Piop.Memory.Value (ValueConfig ValueInput inputLanguage outputLanguage)
open scoped ENNReal Interactive.Choreo.ProtocolNotation

variable (admitted : Admitted)

/-! ## The records and the claims -/

/-- **The bit table of the data of `memory.value`.** For RV64I the committed data of
`memory.value` is the bit table itself (`ValueConfig.native`), so `memory.read` reads it through
the identity map. -/
abbrev valueOracleBits : (ValueConfig.native admitted).Oracle.Data → BitTable admitted :=
  fun d => d

variable {admitted}

/-- **The input of `memory.value`** from the output `y` of `memory.read`: the three value claims
`registersVal`, `ramVal`, `ramFinal`, the points `a_ram`, `p`, `r₄` and the draw `γ_p`.
`crates/binary-jolt-verifier/src/stages/memory/value/verify.rs::from_upstream_with_evaluators` -/
def valueInputOfRead (y : ReadOutput admitted) :
    ValueInput (ValueConfig.native admitted) :=
  ⟨y.values.registersVal, y.values.ramVal, y.values.ramFinal, y.aRam, y.p, y.r₄, y.γp⟩

/-- **The claims before the block**, those of `memory.read`: the six input claims `InputHolds` (the
four read claims and the protected-write residual at `(p, r₃)`, the output residual at `p`) and
the mirror claim at `r₃` for the RAM chunks that Rust tests. -/
def ReadValueInputHolds (x : ReadInput admitted) (d : BitTable admitted) : Prop :=
  InputHolds x d ∧
    RamMirrorRestricted admitted x.r₃ d

/-- **The claims of `memory.read` that `memory.value` does not read**: `rs1Ra`, `rs2Ra`, `rdWa`
are the openings at `(a_reg, r₄)` and `ramRa` at `(a_ram, r₄)` (`trueValues`), and the mirror
residuals vanish at `r₃` and the slices of `a_ram` (`RamMirrorPending`). -/
def UntouchedReadClaims (y : ReadStageOutput admitted)
    (d : BitTable admitted) : Prop :=
  let v := trueValues d y.openings.p y.openings.γp y.openings.aRam
    y.openings.r₄
  (y.openings.values.rs1Ra = v.rs1Ra ∧ y.openings.values.rs2Ra = v.rs2Ra ∧
    y.openings.values.rdWa = v.rdWa ∧ y.openings.values.ramRa = v.ramRa) ∧
    RamMirrorPending admitted y.r₃ y.openings.aRam d

variable (admitted) in
/-- **The output of the block**: the output of `memory.read`, whose three value claims
`memory.value` has reduced, and the output of `memory.value`. -/
structure MemoryReadValueOutput where
  /-- The point `(a_ram, r₄)`, `p`, `γ_p`, the seven values and `r₃` of `memory.read`. -/
  read : ReadStageOutput admitted
  /-- The points `(a_ram, p, r₅)` and the openings of `memory.value`. -/
  value : Memory.Value.ValueOutput (ValueConfig.native admitted)

/-- **The claims after the block**: the openings of `memory.value` at `(a_ram, p, r₅)`, and the
claims of `memory.read` that `memory.value` does not read. -/
def MemoryReadValueOutput.Holds (z : MemoryReadValueOutput admitted) (d : BitTable admitted) :
    Prop :=
  (z.value, d) ∈ outputLanguage (ValueConfig.native admitted) ∧ UntouchedReadClaims z.read d

/-! ## The bridge between the two stages -/

/-- **The register address is the same in both stages**: the top five coordinates
`a_reg = (a_ram)_{a−5..a−1}` that `memory.read` reads are those that `memory.value` reads. -/
theorem registerPoint_eq (aRam : Fin admitted.logKRam → F128) :
    registerPoint aRam = Memory.Value.registerPoint (ValueConfig.native admitted) aRam := by
  funext i
  have bound : admitted.logKRam - 5 + i.val < admitted.logKRam := by
    have : 5 ≤ admitted.logKRam := admitted.dims.ram.1
    omega
  unfold Memory.Value.registerPoint Protocol.EvalContext.slice Protocol.EvalContext.coord
  split
  · rfl
  · exact absurd bound ‹_›

/-- **The input claims of `memory.value` are the three value claims of `memory.read`**: at the
input built from `y`, the three identities of `inputLanguage` hold exactly when `registersVal`,
`ramVal` and `ramFinal` are the openings at their points (`inputLanguage_iff_valueClaims`). -/
theorem mem_inputLanguage_valueInputOfRead (y : ReadOutput admitted)
    (d : BitTable admitted) :
    (valueInputOfRead y, d) ∈ inputLanguage (ValueConfig.native admitted) ↔
      let v := trueValues d y.p y.γp y.aRam y.r₄
      y.values.registersVal = v.registersVal ∧ y.values.ramVal = v.ramVal ∧
        y.values.ramFinal = v.ramFinal := by
  refine (Memory.Value.inputLanguage_iff_valueClaims admitted _ d).trans ?_
  simp only [ValueInput.aReg, valueInputOfRead, trueValues, ← registerPoint_eq,
    threePartValue, twoPartValue, mleAt, Finset.mul_sum, mul_assoc]

/-- **The output claims of `memory.read` are the input claims of `memory.value` and the claims
it does not read.** Forward, for completeness: true openings give the three identities at
`valueInputOfRead`. Backward, for soundness: the three identities and the untouched claims give
all seven openings and the mirror claim. -/
theorem memoryReadStage_post_iff (y : ReadStageOutput admitted)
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
def memoryReadValue : Choreo.OracleScript (ReadInput admitted)
    (ValueConfig.native admitted).Oracle (MemoryReadValueOutput admitted)
    (ValueConfig.native admitted).Oracle (memoryReadValueSpec admitted) Unit Unit :=
  protocol
    input x
    run y ← fun _ => (memoryReadStage admitted (valueOracleBits admitted)).script x
    run z, oracles o ← fun _ =>
      (memoryValueStage (ValueConfig.native admitted)).script (valueInputOfRead y.openings)
    output ⟨y, z⟩, oracles o

/-- **The block is `memory.read`, then `memory.value`, then the output line**, by definition:
`memory.value` runs on the input built from the output `y` of `memory.read`, and the output keeps
both outputs. -/
theorem memoryReadValue_eq_bind (x : ReadInput admitted) :
    memoryReadValue admitted x =
      ((memoryReadStage admitted (valueOracleBits admitted)).script x).bind fun y =>
        ((memoryValueStage (ValueConfig.native admitted)).script
          (valueInputOfRead y.openings)).bind fun z => outputLine ⟨y, z⟩ :=
  rfl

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
theorem eval_memoryReadValue (x : ReadInput admitted) (d : BitTable admitted)
    (trRead : OracleTranscript (memoryReadStage admitted (valueOracleBits admitted)).spec)
    (trValue : OracleTranscript (memoryValueStage (ValueConfig.native admitted)).spec) :
    (memoryReadValue admitted x).eval d (memoryReadValueTranscript admitted trRead trValue) =
      let read := (memoryRead admitted (valueOracleBits admitted) x).eval d trRead
      let value := (memoryValue (ValueConfig.native admitted)
        (valueInputOfRead read.2.1.openings)).eval d trValue
      (read.1 ++ value.1, ⟨read.2.1, value.2.1⟩, d) :=
  eval_runThenRun (memoryReadStage_cert admitted _) (memoryValueStage_cert _)
    (fun y => valueInputOfRead y.openings) MemoryReadValueOutput.mk x d trRead trValue

/-- **The block as a stage**, from the claims before the block to the claims after it. Each
challenge is charged by the stage that draws it. -/
def memoryReadValueStage :
    Stage (ValueConfig.native admitted).Oracle (ReadInput admitted)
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
theorem soundAt_memoryReadValue (x : ReadInput admitted) (d : BitTable admitted) :
    SoundAt (memoryReadValue admitted x) d (ReadValueInputHolds x d) MemoryReadValueOutput.Holds
      (memoryReadValueStage admitted).err := by
  refine (memoryReadStage_cert admitted _).bindScope (frame := True) (fun h => h.1) fun y => ?_
  refine (memoryValueStage_cert _).bindScope
    (fun h => ⟨(memoryReadStage_post_iff y d).mpr h, trivial⟩) fun z => ?_
  exact soundAt_output id

/-- **The block is complete**: from true claims before the block, every honest run accepts, keeps
the data and ends with true claims after it. -/
theorem completeAt_memoryReadValue {x : ReadInput admitted} {d : BitTable admitted}
    (pre : ReadValueInputHolds x d) :
    CompleteAt (memoryReadValue admitted x) d fun z e => e = d ∧ z.Holds d := by
  refine (memoryReadStage_cert admitted _).bindComplete pre fun y post => ?_
  have bridge := (memoryReadStage_post_iff y d).mp post
  refine (memoryValueStage_cert _).bindComplete bridge.1 fun z post => ?_
  exact completeAt_output ⟨rfl, post, bridge.2⟩

/-- **The block is certified**, with the sum of the errors of the two stages. -/
theorem memoryReadValue_cert : (memoryReadValueStage admitted).Cert :=
  Stage.Cert.of_inputs (fun x d => eval_bind_keeps ((memoryReadStage_cert admitted _).keeps x d)
      fun _ => eval_bind_keeps ((memoryValueStage_cert _).keeps _ d) fun _ _ => rfl)
    (fun _ _ pre => completeAt_memoryReadValue admitted pre) (soundAt_memoryReadValue admitted)
    ((memoryReadStage_cert admitted _).sum_errThen_le
      (memoryValueStage_cert _).sum_errThenOutput_le)

/-- **The error of the block** is `(4a + 7t + 3) / |F|`: `(4a + 3t + 1) / |F|` for `memory.read`
(`memoryReadStage_errBound`) and `(4t + 2) / |F|` for `memory.value`
(`memoryValueStage_errBound`). -/
theorem memoryReadValueStage_errBound : (memoryReadValueStage admitted).errBound =
    (4 * admitted.logKRam + 7 * admitted.logT + 3 : ℝ≥0∞) /
      Fintype.card F128 := by
  rw [show (memoryReadValueStage admitted).errBound = _ + _ from rfl, memoryReadStage_errBound,
    memoryValueStage_errBound, ENNReal.div_add_div_same]
  congr 1
  ring

end BinaryJoltQed.Piop.Stages
